"""CPU tests for the GLA draft/target pair (tiny random GLA models, naive
recurrence, no fla). Run from the repo root:
    python sdpo/scripts/gla/test_gla_pair_cpu.py

Checks
  1  forward == token-by-token stateful forward; vmask pads leave the state unchanged
  2  batched prefill + commits of random, per-row different lengths == full forward
  3  SpecLA tree-masked tree_step == full forward on prefix + ancestors (target and draft)
  4  commit_tree (factor gather) == committing the path's tokens
  5  eval decode: greedy == target greedy (batch of different prompts)
  6  T=0.8 2-token output distribution ~ target (lossless), path_topk 2 and full tree
  7  from_pretrained of a main_small_lm-style save (draft_model. keys, tied embeddings)
"""

import json
import os
import random
import sys
import tempfile
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ["GLA_BACKEND"] = "naive"
os.environ.setdefault("GDN_BACKEND", "naive")

import eval_qwen35_tree as ev  # noqa: E402
from gla_lm import GLALM  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)   # login nodes cap CPUs by cgroup; more threads thrash
random.seed(0)
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def err(a, b):
    return (a.float() - b.float()).abs().max().item()


def cfg_of(vocab=67, layers=3, hidden=64, heads=2, tie=False):
    return {"model_type": "gla", "vocab_size": vocab, "hidden_size": hidden, "num_heads": heads,
            "num_hidden_layers": layers, "expand_k": 0.5, "expand_v": 1, "hidden_ratio": 4,
            "norm_eps": 1e-6, "use_short_conv": False, "use_output_gate": True,
            "feature_map": None, "num_kv_heads": None, "tie_word_embeddings": tie}


def make(seed=0, std=0.08, gate_bias=2.0, **kw):
    torch.manual_seed(seed)
    m = GLALM(cfg_of(**kw)).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(std=0.3 if ("embed" in name or "lm_head" in name) else std)
            elif "norm" in name:
                p.normal_(mean=1.0, std=0.1)
        for blk in m.model.layers:   # mixed decays: some dims ~1, some fast
            blk.attn.gk_proj[1].bias.normal_(mean=gate_bias, std=3.0)
    return m


def test_forward(lm):
    V = lm.cfg.vocab_size
    ids = torch.randint(0, V, (2, 17))
    with torch.no_grad():
        ref = lm(ids).logits
        st = None
        outs = []
        for t in range(17):
            o = lm(ids[:, t:t + 1], states=st, want_state=True)
            st = o["states"]
            outs.append(o.logits)
        e1 = err(torch.cat(outs, 1), ref)
        # vmask: right padding inside a chunk is a no-op for the state
        vm = torch.ones(2, 17, dtype=torch.bool)
        vm[0, 9:] = False
        s_pad = lm(ids, want_state=True, vmask=vm)["states"]
        s_ref = lm(ids[:1, :9], want_state=True)["states"]
        e2 = max(err(a[0], b[0]) for a, b in zip(s_pad, s_ref))
    check("1 forward == stepwise stateful forward; vmask pads are no-ops", max(e1, e2) < 1e-4,
          f"(max err {e1:.2e}, {e2:.2e})")


def test_incremental(lm):
    V = lm.cfg.vocab_size
    seqs = [torch.randint(0, V, (n,)).tolist() for n in (19, 26, 31)]
    refs = [lm.full_logits(torch.tensor([s]))[0] for s in seqs]
    cut = [5, 9, 3]
    cache = lm.new_cache(3, 40)
    z = lm.commit(cache, [s[:c] for s, c in zip(seqs, cut)])
    worst = max(err(z[b], refs[b][cut[b] - 1]) for b in range(3))
    pos = list(cut)
    rng = random.Random(1)
    while min(len(s) - p for s, p in zip(seqs, pos)) > 0:
        add = [min(rng.randint(1, 5), len(s) - p) for s, p in zip(seqs, pos)]
        z = lm.commit(cache, [s[p:p + a] for s, p, a in zip(seqs, pos, add)])
        pos = [p + a for p, a in zip(pos, add)]
        worst = max(worst, max(err(z[b], refs[b][pos[b] - 1]) for b in range(3)))
    check("2 batched prefill + ragged commits == full forward", worst < 1e-4,
          f"(max err {worst:.2e})")


def _ancestors(parent, i):
    out = []
    while i >= 0:
        out.append(i)
        i = parent[i]
    return out[::-1]


def test_tree(lm, tag):
    V = lm.cfg.vocab_size
    prompts = [torch.randint(0, V, (n,)).tolist() for n in (7, 12)]
    cache = lm.new_cache(2, 40)
    lm.commit(cache, prompts)
    parent = [[-1, 0, 0, 1, -1, 2, 3, 5], [-1, 0, 1, 1, 2, 0, 5, 3]]
    valid = [[1, 1, 1, 1, 0, 1, 1, 1], [1] * 8]
    toks = torch.randint(0, V, (2, 8))
    buf = lm.new_tree(2)
    logits = []
    for lo, hi in ((0, 5), (5, 6), (6, 8)):
        logits.append(lm.tree_step(cache, buf, toks[:, lo:hi],
                                   torch.tensor([pr[lo:hi] for pr in parent]),
                                   torch.tensor([v[lo:hi] for v in valid]).bool()))
    logits = torch.cat(logits, 1)
    worst = 0.0
    for b in range(2):
        for i in range(8):
            if not valid[b][i]:
                continue
            seq = prompts[b] + [int(toks[b, j]) for j in _ancestors(parent[b], i)]
            worst = max(worst, err(logits[b, i], lm.full_logits(torch.tensor([seq]))[0, -1]))
    check(f"3 [{tag}] tree-masked tree_step == full forward on prefix + ancestors", worst < 1e-4,
          f"(max err {worst:.2e}; one-shot + incremental + padding node)")
    last = torch.tensor([6, 5])
    lm.commit_tree(cache, buf, last)
    nxt = torch.randint(0, V, (2,)).tolist()
    z = lm.commit(cache, [[nxt[0]], [nxt[1]]])
    worst = 0.0
    for b in range(2):
        seq = prompts[b] + [int(toks[b, j]) for j in _ancestors(parent[b], int(last[b]))] + [nxt[b]]
        worst = max(worst, err(z[b], lm.full_logits(torch.tensor([seq]))[0, -1]))
    buf2 = lm.new_tree(2)
    t2 = torch.randint(0, V, (2, 3))
    l2 = lm.tree_step(cache, buf2, t2, torch.tensor([[-1, 0, 0], [-1, 0, 1]]))
    lm.commit_tree(cache, buf2, torch.tensor([2, -1]))
    z2 = lm.commit(cache, [[1], [2]])
    for b in range(2):
        base = prompts[b] + [int(toks[b, j]) for j in _ancestors(parent[b], int(last[b]))] + [nxt[b]]
        pr2 = [-1, 0, 0] if b == 0 else [-1, 0, 1]
        for i in range(3):
            seq = base + [int(t2[b, j]) for j in _ancestors(pr2, i)]
            worst = max(worst, err(l2[b, i], lm.full_logits(torch.tensor([seq]))[0, -1]))
        tail = [int(t2[0, 0]), int(t2[0, 2])] if b == 0 else []
        seq = base + tail + [[1], [2]][b]
        worst = max(worst, err(z2[b], lm.full_logits(torch.tensor([seq]))[0, -1]))
    check(f"4 [{tag}] commit_tree (factor gather) == committing the path tokens", worst < 1e-4,
          f"(max err {worst:.2e}; two rounds, ragged, empty commit)")


def test_decode(tgt, drf):
    V = tgt.cfg.vocab_size
    prompts = [torch.randint(0, V, (n,)).tolist() for n in (5, 9, 6)]
    refs = []
    for p in prompts:
        seq = list(p)
        for _ in range(24):
            seq.append(int(tgt.full_logits(torch.tensor([seq]))[0, -1].argmax()))
        refs.append(seq[len(p):])
    args = SimpleNamespace(temperature=0.0, budget=128, max_new_tokens=14)
    for name, d in (("5a random draft", drf), ("5b draft == target", tgt)):
        pair = SimpleNamespace(target=tgt, draft=d)
        rows, _, _ = ev.decode_batch(pair, prompts, args, [2, 2, 1, 1], 2, set(), seed=0)
        ok, acc, rounds = True, 0, 0
        for ref, r in zip(refs, rows):
            out = r["output_ids"]
            ok &= len(out) >= 14 and out == ref[:len(out)]
            acc += r["acc"]
            rounds += r["rounds"]
        check(f"{name}: greedy tree decode == target greedy (3 ragged prompts)", ok,
              f"(accepted {acc} draft tokens in {rounds} rounds)")


def test_lossless(tgt, drf):
    V = tgt.cfg.vocab_size
    pair = SimpleNamespace(target=tgt, draft=drf)
    prompt = torch.randint(0, V, (6,)).tolist()
    T = 0.8
    p1 = torch.softmax(tgt.full_logits(torch.tensor([prompt]))[0, -1] / T, -1)
    p2 = torch.stack([torch.softmax(tgt.full_logits(torch.tensor([prompt + [y]]))[0, -1] / T, -1)
                      for y in range(V)])
    joint = (p1.unsqueeze(1) * p2).flatten()
    n_rep, per = 20, 200
    n = n_rep * per
    sim = torch.multinomial(joint, n, replacement=True)
    tv0 = 0.5 * (torch.bincount(sim, minlength=V * V).float() / n - joint).abs().sum().item()
    for path_topk in (2, 0):
        args = SimpleNamespace(temperature=T, budget=128, max_new_tokens=2,
                               draft_mode="argmax", verify_mode="eagle")
        counts = {}
        for rep in range(n_rep):
            rows, _, _ = ev.decode_batch(pair, [prompt] * per, args, [3, 2, 1], path_topk,
                                         set(), seed=rep)
            for r in rows:
                k = tuple(r["output_ids"][:2])
                counts[k] = counts.get(k, 0) + 1
        emp = torch.zeros(V * V)
        for (a, b), c in counts.items():
            emp[a * V + b] = c / n
        tv = 0.5 * (emp - joint).abs().sum().item()
        check(f"6 argmax+eagle path_topk={path_topk} T={T} output ~ target (lossless)",
              tv < tv0 * 1.3 + 0.01, f"(TV {tv:.4f}, sampling-noise TV {tv0:.4f}, n={n})")


def test_load():
    m = make(seed=5, tie=True)
    assert m.lm_head.weight is m.model.embeddings.weight
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(m.config, f)
        # main_small_lm saves SmallLMDraftModel.draft_model -> "draft_model." keys
        torch.save({"draft_model." + k: v for k, v in m.state_dict().items()},
                   os.path.join(d, "pytorch_model.bin"))
        m2 = GLALM.from_pretrained(d, torch.float32)
        ids = torch.randint(0, m.cfg.vocab_size, (1, 11))
        e = err(m2(ids).logits, m(ids).logits)
        tied = m2.lm_head.weight is m2.model.embeddings.weight
    check("7 from_pretrained(main_small_lm save, tied) == original", e < 1e-6 and tied,
          f"(max err {e:.2e}, tied={tied})")


def main():
    tgt = make(seed=0)
    drf = make(seed=1, hidden=48, std=0.15, layers=2)
    test_forward(tgt)
    test_incremental(tgt)
    test_tree(tgt, "target")
    test_tree(drf, "draft")
    test_decode(tgt, drf)
    small_t = make(vocab=9, seed=2)
    small_d = make(vocab=9, hidden=48, seed=3, std=0.3)
    test_lossless(small_t, small_d)
    test_load()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
