"""CPU tests for the GLA-pair chain baselines (sdpo/gla_pair_model.py: KL, D-PACE,
D-PAL, GTO through GdnEagleModel's losses). Tiny random GLA models, naive
recurrence. Run from the repo root:
    python sdpo/scripts/gla/test_gla_baselines_cpu.py

Checks
  1  aligned layout: draft logits row t == the draft's full-forward logits at t, and
     tf_kl's loss == KL(p || q) + H(p) over the supervised rows (loss_mask[t + 1])
  2  every mode (tf_kl, dpace, dpal, gto): finite loss, gradient on the draft only
  3  draft_contexts == the draft's prefix state and its logits at each row
  4  expand_topk_tree == brute-force top-k expansion with full forwards (tokens,
     path scores), for a 4,3,2,1 tree and the eval tree 4,3,2,1,1,1,1
  5  GTO with a draft == target: every group's best path is accepted in full
     and the loss is nonzero against a perturbed reference
  6  save_pretrained -> from_pretrained round trip (tied and untied heads)
  7  fast GTO trees (GLA_GTO_IMPL=batch: one chained context pass, batched static-mask
     expansion) == the per-group loop: same nodes and path scores, and the same GTO
     loss / reward / gradient (the CUDA-graph replay is checked by gpu_check.py)
"""

import os
import random
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["GLA_BACKEND"] = "naive"

from gla_lm import GLALM  # noqa: E402
from gla_pair_model import GlaPairModel  # noqa: E402
from test_gla_pair_cpu import check, err, make, FAILS  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)
random.seed(0)


def batch(V, lens, prompt=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = max(lens)
    ids = torch.zeros(len(lens), L, dtype=torch.long)
    lm = torch.zeros(len(lens), L, dtype=torch.long)
    am = torch.zeros(len(lens), L, dtype=torch.long)
    for b, n in enumerate(lens):
        ids[b, :n] = torch.randint(0, V, (n,), generator=g)
        lm[b, prompt:n] = 1
        am[b, :n] = 1
    return ids, am, lm


def pair(top_k=(4, 3, 2, 1, 1, 1, 1), same=False):
    tgt = make(seed=0)
    drf = make(seed=0) if same else make(seed=1, hidden=48, std=0.15, layers=2)
    return GlaPairModel(tgt, drf, gamma=len(top_k), top_k_per_depth=top_k)


def test_layout():
    m = pair()
    V = m.target_model.cfg.vocab_size
    ids, am, lm = batch(V, (21, 16))
    with torch.no_grad():
        dz = m.aligned(m.draft_model, m.draft_tf(ids, None))
        e1 = max(err(dz[b, :n], m.draft_model.full_logits(ids[b:b + 1, :n])[0])
                 for b, n in enumerate((21, 16)))
        loss, _, met = m(ids, am, lm, mode="tf_kl")
        tz = m.target_model(ids).logits
        lp = F.log_softmax(tz[:, :-1].float(), -1)
        lq = F.log_softmax(dz[:, :-1].float(), -1)
        mf = lm[:, 1:].float()
        ce = (-(lp.exp() * lq).sum(-1) * mf).sum() / mf.sum()
        kl = ((lp.exp() * (lp - lq)).sum(-1) * mf).sum() / mf.sum()
    ok = e1 < 1e-5 and abs(loss.item() - ce.item()) < 1e-4 and abs(met["kl_loss"] - kl.item()) < 1e-4
    check("1 aligned layout: row t predicts t + 1, tf_kl == cross-entropy to p, kl metric == KL",
          ok, f"(logit err {e1:.1e}, loss {loss.item():.5f} vs {ce.item():.5f}, "
              f"kl {met['kl_loss']:.5f} vs {kl.item():.5f}, rows {met['num_anchors']})")


def test_modes():
    V = 67
    ids, am, lm = batch(V, (40, 33), seed=1)
    for mode in ("tf_kl", "dpace", "dpal", "gto"):
        m = pair(top_k=(4, 3, 2, 1))
        if mode == "gto":
            m.init_ref_draft(None)
            with torch.no_grad():   # a reference that differs from the current draft
                for p in m.ref_draft.parameters():
                    p.add_(0.05 * torch.randn_like(p))
        m.train()
        random.seed(3)
        loss, _, met = m(ids, am, lm, mode=mode, path_topk=4)
        loss.backward()
        gd = sum(p.grad.abs().sum().item() for p in m.draft_model.parameters() if p.grad is not None)
        gt = sum(0 if p.grad is None else p.grad.abs().sum().item() for p in m.target_model.parameters())
        extra = {k: round(v, 4) for k, v in met.items() if k in ("dpal_alpha", "gto_loss", "gto_reward")}
        check(f"2 mode {mode}: finite loss, grad on draft only",
              torch.isfinite(loss).item() and gd > 0 and gt == 0,
              f"(loss {loss.item():.4f}, |grad draft| {gd:.3g}, target {gt:g} {extra})")


def test_contexts():
    m = pair()
    d = m.draft_model
    V = d.cfg.vocab_size
    ids, _, _ = batch(V, (30,), seed=2)
    rows = [5, 6, 7, 8, 17]
    cache, hid, lg = m.draft_contexts(d, ids, None, 0, rows)
    worst = 0.0
    with torch.no_grad():
        for j, r in enumerate(rows):
            out = d(ids[:, :r + 1], want_state=True)
            worst = max(worst, err(lg[j], out.logits[0, -1]))
            worst = max(worst, max(err(cache.rec[i][j], s[0]) for i, s in enumerate(out["states"])))
    ok = worst < 1e-4 and cache.lens.tolist() == [r + 1 for r in rows]
    check("3 draft_contexts == prefix state + logits at each row", ok, f"(max err {worst:.1e})")


def brute_tree(d, prefix, top_k):
    """Full-forward top-k expansion: nodes in tree_paths layout + leaf scores."""
    level = [([], 0.0)]
    nodes = []
    for k in top_k:
        nxt = []
        for path, s in level:
            lp = F.log_softmax(d.full_logits(torch.tensor([prefix + path]))[0, -1].float(), -1)
            v, t = lp.topk(k)
            for c in range(k):
                nxt.append((path + [int(t[c])], s + float(v[c])))
        nodes += [p[-1] for p, _ in nxt]
        level = nxt
    return nodes, [s for _, s in level]


def test_tree():
    for top_k in ((4, 3, 2, 1), (4, 3, 2, 1, 1, 1, 1)):
        m = pair(top_k=top_k)
        d = m.draft_model
        V = d.cfg.vocab_size
        ids, _, _ = batch(V, (26,), seed=4)
        rows = [9, 10, 20]
        cache, hid, lg = m.draft_contexts(d, ids, None, 0, rows)
        nodes, sc = m.expand_topk_tree(d, cache, hid, lg, list(top_k))
        ok, worst = True, 0.0
        for j, r in enumerate(rows):
            bn, bs = brute_tree(d, ids[0, :r + 1].tolist(), top_k)
            ok &= nodes[j].tolist() == bn
            worst = max(worst, (sc[j] - torch.tensor(bs)).abs().max().item())
        ok &= nodes.size(1) == m.paths.max().item() + 1 and sc.size(1) == m.paths.size(0)
        check(f"4 expand_topk_tree {','.join(map(str, top_k))} == brute-force expansion",
              ok and worst < 1e-4, f"(nodes match {ok}, score err {worst:.1e}, {nodes.size(1)} nodes)")


def test_gto_accept():
    """Draft == target on the target's greedy continuation: the best kept path is
    accepted in full, so every group survives. The reference is the draft plus
    noise of scale `sc`; PPO only passes gradient where the probability ratio is
    inside its clamp (0.1, 10) and the clip, so a far-off reference (ratio > 10)
    gives a live loss with zero gradient. Report every scale; require a live loss
    for all and a live gradient once the reference is close."""
    top_k = (4, 3, 2, 1, 1, 1, 1)
    V = 67
    ids, am, lm = batch(V, (48, 48), seed=5)
    base = pair(top_k=top_k, same=True)
    with torch.no_grad():   # teacher-forced data = the target's own greedy continuation
        for b in range(2):
            for t in range(4, 48):
                ids[b, t] = base.target_model.full_logits(ids[b:b + 1, :t])[0, -1].argmax()
    res = []
    for sc in (0.1, 0.03, 0.01):
        m = pair(top_k=top_k, same=True)
        m.init_ref_draft(None)
        torch.manual_seed(11)
        with torch.no_grad():
            for p in m.ref_draft.parameters():
                p.add_(sc * torch.randn_like(p))
        m.train()
        random.seed(7)
        gl, gr = m._gto_loss(ids, None, m.aligned(m.draft_model, m.draft_tf(ids, None)),
                             m.target_model(ids).logits, lm, 4, len(top_k))
        gl.backward()
        gd = sum(p.grad.abs().sum().item() for p in m.draft_model.parameters() if p.grad is not None)
        res.append((sc, gl.item(), gr, gd))
    live = all(torch.isfinite(torch.tensor(l)) and l != 0 for _, l, _, _ in res)
    grad = any(g > 0 for s, _, _, g in res if s <= 0.03)
    check("5 GTO, draft == target on greedy data: live loss; gradient with a near reference",
          live and grad, "(" + "; ".join(f"ref noise {s}: loss {l:.3f} reward {r:.2f} |grad| {g:.3g}"
                                         for s, l, r, g in res) + ")")


def test_gto_fast():
    top_k = (4, 3, 2, 1, 1, 1, 1)
    V = 67
    ids, am, lm = batch(V, (48, 40), seed=9)
    m = pair(top_k=top_k, same=True)    # draft == target on greedy data: groups survive
    with torch.no_grad():
        for b, n in ((0, 48), (1, 40)):
            for t in range(4, n):
                ids[b, t] = m.target_model.full_logits(ids[b:b + 1, :t])[0, -1].argmax()
    m.init_ref_draft(None)
    torch.manual_seed(11)
    with torch.no_grad():
        for p in m.ref_draft.parameters():
            p.add_(0.03 * torch.randn_like(p))
    groups = [(0, 5), (0, 17), (0, 30), (1, 8), (1, 33)]
    out = {}
    for impl in ("loop", "batch"):
        os.environ["GLA_GTO_IMPL"] = impl
        out[impl] = m.gto_trees(m.draft_model, ids, None, groups, 4, list(top_k))
    nodes_ok = torch.equal(out["loop"][0], out["batch"][0])
    sc_err = err(out["loop"][1], out["batch"][1])
    res = {}
    for impl in ("loop", "batch"):
        os.environ["GLA_GTO_IMPL"] = impl
        m.zero_grad(set_to_none=True)
        m.train()
        random.seed(3)
        dz = m.aligned(m.draft_model, m.draft_tf(ids, None))
        gl, gr = m._gto_loss(ids, None, dz, m.target_model(ids).logits, lm, 4, len(top_k))
        gl.backward()
        g = torch.cat([p.grad.flatten() for p in m.draft_model.parameters() if p.grad is not None])
        res[impl] = (gl.item(), gr, g)
    os.environ.pop("GLA_GTO_IMPL")
    (l0, r0, g0), (l1, r1, g1) = res["loop"], res["batch"]
    ok = nodes_ok and sc_err < 1e-4 and l0 != 0 and abs(l0 - l1) < 1e-6 and abs(r0 - r1) < 1e-6 and err(g0, g1) < 1e-6
    check("7 fast GTO trees (batched, static mask) == per-group loop", ok,
          f"(nodes equal {nodes_ok}, score err {sc_err:.1e}, loss {l0:.5f}/{l1:.5f}, "
          f"reward {r0:.4f}/{r1:.4f}, grad err {err(g0, g1):.1e})")


def test_save():
    ok, worst = True, 0.0
    for tie in (False, True):
        m = make(seed=6, tie=tie)
        with tempfile.TemporaryDirectory() as dd:
            m.save_pretrained(dd)
            m2 = GLALM.from_pretrained(dd, torch.float32)
            ids = torch.randint(0, m.cfg.vocab_size, (1, 13))
            worst = max(worst, err(m2(ids).logits, m(ids).logits))
            ok &= (m2.lm_head.weight is m2.model.embeddings.weight) == tie
    check("6 save_pretrained -> from_pretrained (untied, tied)", ok and worst < 1e-6,
          f"(max err {worst:.1e})")


def main():
    test_layout()
    test_modes()
    test_contexts()
    test_tree()
    test_gto_accept()
    test_gto_fast()
    test_save()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
