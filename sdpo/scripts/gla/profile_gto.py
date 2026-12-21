"""Where does a GLA GTO training micro-step spend its time? (run in a held GPU)
    source sdpo/slurm/gla_common.sh && GLA_GTO_IMPL=graph python sdpo/scripts/gla/profile_gto.py [n] [--trace]

Wraps the pieces of GdnEagleModel.forward(mode=gto) with synchronized timers:
target forward, draft teacher-forced forward, gto_contexts, tree expansion (per
draft), the rest of the GTO loss, backward. Prints the mean ms per piece over n
samples (after 2 warm-up samples), the CUDA kernel count per step and, with
--trace, a torch.profiler table of the top ops.
"""

import os
import sys
import time
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from data_gdn import DataCollator, build_dataset_gdn  # noqa: E402
from gla_lm import resolve_path  # noqa: E402
from gla_pair_model import GlaPairModel  # noqa: E402

DRAFT = os.environ.get("DRAFT0", "fla-hub/gla-340M-15B")
BASE = os.environ.get("BASE", "fla-hub/gla-2.7B-100B")
TRAIN = os.environ.get("TRAIN", "/scratch/yf3005/gto_data/gla27b/split/train.jsonl")
T = defaultdict(float)


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize()
        t0 = time.time()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        T[name] += time.time() - t0
        return out
    return wrap


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(args[0]) if args else 12
    dev = torch.device("cuda")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_path(BASE))
    ds = build_dataset_gdn(tok, TRAIN, 2048, max_samples=n + 2, gamma=7)
    coll = DataCollator()
    data = [{k: v.to(dev) for k, v in coll([ds[i]]).items()} for i in range(len(ds))]
    m = GlaPairModel(BASE, resolve_path(DRAFT), dtype=torch.bfloat16).to(dev)
    m.init_ref_draft(resolve_path(DRAFT), torch.bfloat16)
    m.ref_draft.to(dev)
    m.train()
    impl = os.environ.get("GLA_GTO_IMPL", "graph")
    m.target_features = timed("target fwd", m.target_features)
    m.draft_tf = timed("draft tf fwd (cur+ref)", m.draft_tf)
    if impl == "loop":
        m.draft_contexts = timed("contexts", m.draft_contexts)
        m.expand_topk_tree = timed("tree expand", m.expand_topk_tree)
    else:
        m.gto_contexts = timed("contexts", m.gto_contexts)
        if impl == "graph":   # no sync inside expand_static: it runs under graph capture
            m._graph_expand = timed("tree expand", m._graph_expand)
        else:
            m.expand_static = timed("tree expand", m.expand_static)
    m._gto_loss = timed("gto loss total", m._gto_loss)
    tot, nk = 0.0, []
    for s, x in enumerate(data):
        if s == 2:
            T.clear()
            tot = 0.0
        torch.cuda.synchronize()
        t0 = time.time()
        loss, _, _ = m(x["input_ids"], x["attention_mask"], x["loss_mask"], mode="gto",
                       gamma=7, gto_coef=0.1, path_topk=4)
        torch.cuda.synchronize()
        t1 = time.time()
        loss.backward()
        torch.cuda.synchronize()
        T["backward"] += time.time() - t1
        tot += time.time() - t0
        m.draft_model.zero_grad(set_to_none=True)
    k = max(len(data) - 2, 1)
    L = sum(int(x["input_ids"].shape[1]) for x in data[2:]) / k
    print(f"[{impl}] {k} samples, mean len {L:.0f}: {1000 * tot / k:.0f} ms / micro-step", flush=True)
    for name, v in sorted(T.items(), key=lambda kv: -kv[1]):
        print(f"  {name:26s} {1000 * v / k:8.1f} ms  ({100 * v / tot:4.1f}%)", flush=True)
    if "--trace" in sys.argv:
        from torch.profiler import ProfilerActivity, profile
        x = data[2]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            loss, _, _ = m(x["input_ids"], x["attention_mask"], x["loss_mask"], mode="gto",
                           gamma=7, gto_coef=0.1, path_topk=4)
            loss.backward()
            torch.cuda.synchronize()
        ev = prof.key_averages()
        n_k = sum(e.count for e in ev if e.device_type is not None and "cuda" in str(e.device_type).lower())
        print(f"CUDA kernel launches in one step: ~{n_k}", flush=True)
        print(ev.table(sort_by="self_cpu_time_total", row_limit=20), flush=True)


if __name__ == "__main__":
    main()
