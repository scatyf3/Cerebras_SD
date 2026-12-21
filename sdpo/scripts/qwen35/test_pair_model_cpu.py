"""CPU tests for sdpo/qwen35_pair_model.Qwen35PairModel (the trainer side of the
Qwen3.5 pair) on tiny random Qwen3.5 text models. Run from the repo root,
without fla on PYTHONPATH (HF then uses its torch GDN path):
    python sdpo/scripts/qwen35/test_pair_model_cpu.py

Checks
  1  draft_contexts: root logits at each row == HF full forward at that row
  2  expand_topk_tree == brute-force top-k tree from full forwards (tokens and path scores)
  3  gto_trees (one chained pass, batched) == GdnEagleModel.gto_trees (group at a time)
  4  tf_kl loss == mean over supervised rows of CE(target softmax, draft log-softmax)
  5  every mode: finite loss, grads on the draft only (gto: with a separate reference draft)
  6  hf_epoch round trip: save_pretrained -> qwen35_pair.load_qwen35 gives the same logits
"""

import copy
import os
import random
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["GDN_BACKEND"] = "naive"

from test_qwen35_pair_cpu import check, err, make, FAILS  # noqa: E402

from gdn_eagle_model import GdnEagleModel  # noqa: E402
from qwen35_pair import load_qwen35  # noqa: E402
from qwen35_pair_model import Q35LM, Qwen35PairModel  # noqa: E402

torch.set_num_threads(1)


def build(gto=False):
    hf_t = make(seed=0)
    hf_d = make(layers=4, hidden=48, seed=1, std=0.15)
    m = Qwen35PairModel(Q35LM(hf_t), Q35LM(hf_d), dtype=torch.float32, gamma=4,
                        top_k_per_depth=(3, 2, 1, 1))
    if gto:
        m.init_ref_draft(Q35LM(copy.deepcopy(hf_d)), torch.float32)
    return m


def full_logits(lm, ids):
    with torch.no_grad():
        return lm.logits(lm.hidden(torch.tensor([ids])))[0]


def brute_tree(lm, prefix, top_k):
    """Top-k tree by full forwards: nodes in tree_paths' depth-major layout, leaf scores."""
    lp = F.log_softmax(full_logits(lm, prefix)[-1].float(), -1)
    sc, tok = lp.topk(top_k[0])
    level = [([t], s) for t, s in zip(tok.tolist(), sc.tolist())]
    nodes = [p[-1] for p, _ in level]
    for k in top_k[1:]:
        nxt = []
        for path, s in level:
            lp = F.log_softmax(full_logits(lm, prefix + path)[-1].float(), -1)
            c_sc, c_tok = lp.topk(k)
            nxt += [(path + [t], s + cs) for t, cs in zip(c_tok.tolist(), c_sc.tolist())]
        level = nxt
        nodes += [p[-1] for p, _ in level]
    return nodes, [s for _, s in level]


def main():
    random.seed(0)
    m = build()
    d = m.draft_model
    L = 40
    ids = torch.randint(0, 67, (1, L))
    rows = [5, 6, 7, 20, 21, 22]

    st, _, lg = m.draft_contexts(d, ids, None, 0, rows)
    ref = full_logits(d, ids[0].tolist())
    check("1 draft_contexts root logits == full forward", err(lg, ref[rows]) < 1e-4,
          f"(err {err(lg, ref[rows]):.2e}, lens {st.lens.tolist()})")

    top_k = m.top_k_per_depth
    nodes, sc = m.expand_topk_tree(d, st, None, lg, top_k)
    ok_tok, worst = True, 0.0
    for j, r in enumerate(rows):
        bn, bs = brute_tree(d, ids[0, :r + 1].tolist(), top_k)
        ok_tok &= nodes[j].tolist() == bn
        worst = max(worst, (sc[j] - torch.tensor(bs)).abs().max().item())
    check("2 expand_topk_tree == brute-force tree", ok_tok and worst < 1e-3,
          f"(tokens equal {ok_tok}, score err {worst:.2e})")

    groups = [(0, 3), (0, 15)]
    n1, s1 = m.gto_trees(d, ids, None, groups, 4, top_k)
    n0, s0 = GdnEagleModel.gto_trees(m, d, ids, None, groups, 4, top_k)
    check("3 batched gto_trees == group-at-a-time loop",
          torch.equal(n1, n0) and err(s1, s0) < 1e-4, f"(score err {err(s1, s0):.2e})")

    lm = torch.zeros(1, L, dtype=torch.long)
    lm[0, 8:] = 1
    am = torch.ones(1, L, dtype=torch.long)
    m.train()
    loss, _, met = m(ids, am, lm, mode="tf_kl")
    with torch.no_grad():
        tz = full_logits(m.target_model, ids[0].tolist())
    dz = d.logits(d.hidden(ids))[0]
    mask = lm[0, 1:].bool()
    ce = -(F.softmax(tz[:-1].float(), -1) * F.log_softmax(dz[:-1].float(), -1)).sum(-1)[mask].mean()
    check("4 tf_kl loss == masked CE(p_target, q_draft)", abs(loss.item() - ce.item()) < 1e-4,
          f"({loss.item():.5f} vs {ce.item():.5f}, kl {met['kl_loss']:.4f}, tau {met['eal_mean']:.3f})")

    for mode in ("tf_kl", "dpace", "dpal", "gto"):
        mm = build(gto=mode == "gto")
        mm.train()
        random.seed(1)
        loss, _, met = mm(ids, am, lm, mode=mode, dpace_alpha=0.1, dpal_rho=0.3, gto_coef=0.1,
                          path_topk=2)
        loss.backward()
        g_d = sum(p.grad.abs().sum().item() for p in mm.draft_model.parameters() if p.grad is not None)
        g_t = [p for p in mm.target_model.parameters() if p.grad is not None]
        g_r = [p for p in mm.ref_draft.parameters() if p.grad is not None] if mm.ref_draft else []
        extra = {k: round(v, 4) for k, v in met.items() if k in ("gto_loss", "gto_reward", "dpal_alpha")}
        check(f"5 mode {mode}: finite loss, draft-only grads",
              torch.isfinite(loss).item() and g_d > 0 and not g_t and not g_r,
              f"(loss {loss.item():.4f}, |g_draft| {g_d:.3e} {extra})")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d.save_pretrained(tmp)
        back = load_qwen35(tmp, torch.float32)
        with torch.no_grad():
            e = err(back(ids).logits[0], d.logits(d.hidden(ids))[0])
        check("6 save_pretrained -> load_qwen35 round trip", e < 1e-5, f"(err {e:.2e})")

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
