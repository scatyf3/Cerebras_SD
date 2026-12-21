"""Regenerate ShareGPT answers with a GDN or GLA base model (target self-distillation data).

For each conversation, the first human turn becomes "<s>User: {q}\\nAssistant:"
and the target continues it with temperature sampling (T=0.7, top-p 0.9 by
default) until EOS, a stop string ("\\nUser:" or "\\nAssistant:"), or
--max-new-tokens. The base model has no chat template, so a stop string ends
most answers.

Output: one JSON line per conversation,
  {"id", "conversations": [{"from": "human", "value": q},
                           {"from": "gpt", "value": a, "finish": "eos"|"stop"|"length"}]}
Appends to --output and skips ids already in it, so a requeued job resumes.
--shard / --num-shards split the prompts across jobs (merge the shard files after).

Decoding: GdnLM (sdpo/gdn_lm.py) or, for model_type "gla", GLALM (sdpo/gla_lm.py),
with explicit recurrent state. Each prompt is
prefilled alone (recurrent state needs no padding), then all rows of a batch
step together one token at a time.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_gdn import PROMPT_TEMPLATE  # noqa: E402
import gdn_lm  # noqa: E402
import gla_lm  # noqa: E402
from gdn_lm import resolve_path  # noqa: E402

# The base model has no chat template; besides a new "User:" turn it often
# starts another "Assistant:" turn that repeats the answer.
STOPS = ("\nUser:", "\nAssistant:")


def first_stop(text):
    cuts = [c for c in (text.find(s) for s in STOPS) if c >= 0]
    return min(cuts) if cuts else -1


# First turns that only make sense mid-conversation (ShareGPT splits long chats).
FILLER = {"continue", "please continue", "continue please", "go on", "keep going", "more", "next",
          "elaborate", "thank you", "thanks", "finish your answer", "expand code further",
          "add more points", "test"}


def load_prompts(path, min_chars=10):
    """(id, first human turn) pairs, deduplicated by text (first id kept); drops
    turns shorter than min_chars and continuation filler such as "continue"."""
    with open(path) as f:   # jsonl: split on "\n" only; str.splitlines also cuts at
        text = f.read().strip()  # U+2028, U+0085, \x1c.. inside JSON strings
    data = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.split("\n") if l.strip()]
    out, seen = [], set()
    for i, conv in enumerate(data):
        turns = conv.get("conversations") or []
        q = next((t.get("value", "") for t in turns if t.get("from") in ("human", "user")), "").strip()
        key = q.lower().rstrip(".!? ")
        if len(q) < min_chars or key in FILLER or q in seen:
            continue
        seen.add(q)
        out.append((str(conv.get("id", i)), q))
    return out


def sample_top_p(logits, T, top_p, gen):
    if T <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / T, dim=-1)
    sp, si = probs.sort(dim=-1, descending=True)
    cum = sp.cumsum(-1)
    sp = sp.masked_fill(cum - sp > top_p, 0.0)
    choice = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
    return si.gather(-1, choice).squeeze(-1)


@torch.inference_mode()
def generate_batch(model, tok, prompts, args, gen):
    dev = model.lm_head.weight.device
    lib = gla_lm if isinstance(model, gla_lm.GLALM) else gdn_lm
    state_cat, state_index = lib.state_cat, lib.state_index
    states, last = [], []
    for ids in prompts:
        out = model(torch.tensor([ids], device=dev), want_state=True)
        states.append(out["states"])
        last.append(model.logits(out["hidden"][:, -1]))
    state = state_cat(states)
    logits = torch.cat(last, 0)
    B = len(prompts)
    gen_ids = [[] for _ in range(B)]
    finish = [None] * B
    alive = torch.arange(B, device=dev)
    for step in range(args.max_new_tokens):
        nxt = sample_top_p(logits, args.temperature, args.top_p, gen)
        nxt_l = nxt.tolist()
        rows = alive.tolist()
        keep = []
        for j, b in enumerate(rows):
            gen_ids[b].append(nxt_l[j])
            if nxt_l[j] == tok.eos_token_id:
                finish[b] = "eos"
            elif (step + 1) % 16 == 0 and first_stop(tok.decode(gen_ids[b][-40:])) >= 0:
                finish[b] = "stop"
            else:
                keep.append(j)
        if not keep:
            break
        if len(keep) < len(rows):
            k = torch.tensor(keep, device=dev)
            alive, nxt, state = alive[k], nxt[k], state_index(state, k)
        out = model(nxt.view(-1, 1), states=state, want_state=True)
        state = out["states"]
        logits = model.logits(out["hidden"][:, -1])
    res = []
    for b in range(B):
        ids = gen_ids[b]
        if finish[b] == "eos":
            ids = ids[:-1]
        text = tok.decode(ids, skip_special_tokens=True)
        cut = first_stop(text)
        if cut >= 0:
            text, finish[b] = text[:cut], "stop"
        res.append((text.strip(), finish[b] or "length"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="ShareGPT JSON array or jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--min-prompt-chars", type=int, default=10)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    path = resolve_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    cls = gla_lm.GLALM if gla_lm.is_gla(path) else gdn_lm.GdnLM
    model = cls.from_pretrained(path, torch.bfloat16).cuda().eval()
    model.restore_fp32_gates()

    prompts = load_prompts(args.data, args.min_prompt_chars)
    if args.max_samples:
        prompts = prompts[:args.max_samples]
    prompts = prompts[args.shard::args.num_shards]
    done = set()
    if os.path.isfile(args.output):
        with open(args.output) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:  # noqa: BLE001 - torn last line after a kill
                    pass
    todo = [(i, q) for i, q in prompts if i not in done]
    print(f"[regen] {len(prompts)} prompts in shard {args.shard}/{args.num_shards}, "
          f"{len(done)} done, {len(todo)} to go", flush=True)
    enc = []
    for i, q in todo:
        ids = tok(PROMPT_TEMPLATE.format(q=q)).input_ids
        if len(ids) > args.max_prompt_tokens:   # keep the head of the question + the template tail
            tail = tok(PROMPT_TEMPLATE.format(q="")).input_ids[1:]
            ids = ids[:args.max_prompt_tokens - len(tail)] + tail
            q = tok.decode(ids[1:len(ids) - len(tail)], skip_special_tokens=True)
        enc.append((i, q, ids))
    enc.sort(key=lambda r: len(r[2]))           # similar prompt lengths per batch
    gen = torch.Generator(device="cuda")
    gen.manual_seed(args.seed * 1000 + args.shard)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    t0, n_out, stats = time.time(), 0, {"eos": 0, "stop": 0, "length": 0}
    with open(args.output, "a") as fout:
        for s in range(0, len(enc), args.batch_size):
            chunk = enc[s:s + args.batch_size]
            res = generate_batch(model, tok, [c[2] for c in chunk], args, gen)
            for (i, q, _), (a, fin) in zip(chunk, res):
                if not a:
                    continue
                stats[fin] += 1
                fout.write(json.dumps({"id": i, "conversations": [
                    {"from": "human", "value": q},
                    {"from": "gpt", "value": a, "finish": fin}]}) + "\n")
                n_out += 1
            fout.flush()
            el = time.time() - t0
            print(f"[regen] {s + len(chunk)}/{len(enc)} written={n_out} {stats} "
                  f"{el / 60:.1f} min, eta {el / (s + len(chunk)) * (len(enc) - s - len(chunk)) / 60:.0f} min",
                  flush=True)
    print(f"[regen] done: {n_out} written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
