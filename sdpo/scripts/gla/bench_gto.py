"""GPU check + timing of the GLA GTO tree expansion (gla_pair_model.gto_trees,
GLA_GTO_IMPL = loop | batch | graph) on the real pair and training data:
    source sdpo/slurm/gla_common.sh && python sdpo/scripts/gla/bench_gto.py [n_samples]

  E  on n samples, with the same random groups: batch and graph give the loop's
     tree nodes (exact) and path scores, and the same GTO loss / reward
  U  after an in-place update of the draft weights (what the optimizer does),
     the replayed graph still matches the eager expansion
  S  seconds per gto training micro-step (forward + backward, gto_coef 0.1) for
     each impl, and tf_kl for reference
"""

import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from data_gdn import DataCollator, build_dataset_gdn  # noqa: E402
from gla_lm import resolve_path  # noqa: E402
from gla_pair_model import GlaPairModel  # noqa: E402

DRAFT = os.environ.get("DRAFT0", "fla-hub/gla-340M-15B")
BASE = os.environ.get("BASE", "fla-hub/gla-2.7B-100B")
TRAIN = os.environ.get("TRAIN", "/scratch/yf3005/gto_data/gla27b/split/train.jsonl")
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    dev = torch.device("cuda")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_path(BASE))
    ds = build_dataset_gdn(tok, TRAIN, 2048, max_samples=n, gamma=7)
    coll = DataCollator()
    data = [{k: v.to(dev) for k, v in coll([ds[i]]).items()} for i in range(len(ds))]
    m = GlaPairModel(BASE, resolve_path(DRAFT), dtype=torch.bfloat16).to(dev)
    m.init_ref_draft(resolve_path(DRAFT), torch.bfloat16)
    m.ref_draft.to(dev)
    top_k = m.top_k_per_depth

    def groups_of(x, seed):
        lm = x["loss_mask"]
        mask = lm[:, 1:].bool().cpu().numpy()
        rnd = random.Random(seed)
        ok = [i for i in range(1, mask.shape[1] - 4 + 1) if mask[0, i:i + 4].all()]
        rnd.shuffle(ok)
        ch = []
        for i in ok:
            if all(abs(i - j) >= 4 for j in ch):
                ch.append(i)
            if len(ch) == 2:
                break
        return [(0, i) for i in sorted(ch)]

    # E: trees and loss agree
    worst_sc, nodes_ok, loss_err, n_live = 0.0, True, 0.0, 0
    for s, x in enumerate(data):
        g = groups_of(x, s)
        if not g:
            continue
        out = {}
        for impl in ("loop", "batch", "graph"):
            os.environ["GLA_GTO_IMPL"] = impl
            out[impl] = m.gto_trees(m.draft_model, x["input_ids"], None, g, 4, top_k)
        for impl in ("batch", "graph"):
            nodes_ok &= torch.equal(out["loop"][0], out[impl][0])
            worst_sc = max(worst_sc, (out["loop"][1] - out[impl][1]).abs().max().item())
        ls = {}
        for impl in ("loop", "graph"):
            os.environ["GLA_GTO_IMPL"] = impl
            m.train()
            random.seed(100 + s)
            _, _, met = m(x["input_ids"], x["attention_mask"], x["loss_mask"], mode="gto",
                          gamma=7, gto_coef=0.1, path_topk=4)
            ls[impl] = (met["gto_loss"], met["gto_reward"])
        loss_err = max(loss_err, abs(ls["loop"][0] - ls["graph"][0]), abs(ls["loop"][1] - ls["graph"][1]))
        n_live += ls["loop"][0] != 0
    check("E batch/graph trees and GTO loss == loop", nodes_ok and worst_sc < 1e-2 and loss_err < 1e-3,
          f"(nodes equal {nodes_ok}, max score diff {worst_sc:.2e}, max loss/reward diff {loss_err:.2e}, "
          f"{n_live}/{len(data)} samples with a live GTO loss)")

    # U: graph sees in-place weight updates
    x = data[0]
    g = groups_of(x, 0)
    with torch.no_grad():
        for p in m.draft_model.parameters():
            p.add_(1e-3 * torch.randn_like(p) * p.abs().mean())
    os.environ["GLA_GTO_IMPL"] = "batch"
    eb = m.gto_trees(m.draft_model, x["input_ids"], None, g, 4, top_k)
    os.environ["GLA_GTO_IMPL"] = "graph"
    eg = m.gto_trees(m.draft_model, x["input_ids"], None, g, 4, top_k)
    os.environ["GLA_GTO_IMPL"] = "loop"
    el = m.gto_trees(m.draft_model, x["input_ids"], None, g, 4, top_k)
    check("U graph replay after an in-place draft update == eager",
          torch.equal(eb[0], eg[0]) and torch.equal(el[0], eg[0]),
          f"(score diff {(eb[1] - eg[1]).abs().max().item():.2e})")

    # S: step time
    res = {}
    for name, mode, impl in (("tf_kl", "tf_kl", "graph"), ("gto loop", "gto", "loop"),
                             ("gto batch", "gto", "batch"), ("gto graph", "gto", "graph")):
        os.environ["GLA_GTO_IMPL"] = impl
        m.train()
        ts = []
        for s, x in enumerate(data):
            torch.cuda.synchronize()
            t0 = time.time()
            loss, _, _ = m(x["input_ids"], x["attention_mask"], x["loss_mask"], mode=mode,
                           gamma=7, gto_coef=0.1, path_topk=4)
            loss.backward()
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
            m.draft_model.zero_grad(set_to_none=True)
        res[name] = sum(ts[2:]) / max(len(ts) - 2, 1)
    print("[S] s per micro-step: " + "  ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)
    print(f"[S] speedup graph vs loop {res['gto loop'] / res['gto graph']:.2f}x, "
          f"gto graph / tf_kl {res['gto graph'] / res['tf_kl']:.2f}x; peak mem "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
