"""Chain baselines (teacher-forced KL, D-PACE, D-PAL, GTO) for the Qwen3.5 pair:
a standalone Qwen3.5-0.8B draft LM for a frozen Qwen3.5-9B target. Both are
Gated DeltaNet + gated full-attention hybrids (sdpo/qwen35_pair.py).

Qwen35PairModel reuses GdnEagleModel's forward and losses unchanged and only
replaces the model-specific hooks, like sdpo/gla_pair_model.GlaPairModel:
  target_features  target last hidden states (HF forward over the whole sequence)
  draft_tf         draft last hidden states, teacher forced (HF forward, with grad)
  aligned          draft logits; row t predicts token t + 1, the same row as the
                   target's (no EAGLE slot shift), so every supervised row counts
  draft_contexts   draft HybridCache after tokens 0..r for each row r (one chained
                   HybridLM.commit pass) + the root logits of row r
  expand_topk_tree the deterministic top-k tree from those caches through
                   HybridLM.tree_step (SpecLA tree-masked verify from the committed
                   state), in tree_paths' depth-major layout
so the GTO trees are the trees the eval (eval_qwen35_tree.py) drafts.
Trained by sdpo/main_gdn_eagle.py, which picks this class for a Qwen3.5 target.
"""

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdn_eagle_model import GdnEagleModel, tree_paths
from qwen35_pair import HybridCache, HybridLM, load_qwen35


def is_qwen35(path):
    """True if `path` (local dir) holds a Qwen3.5 checkpoint (model_type qwen3_5*)."""
    try:
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
    except Exception:  # noqa: BLE001 - no local config: not ours
        return False
    mt = cfg.get("model_type", "") or (cfg.get("text_config") or {}).get("model_type", "")
    return str(mt).startswith("qwen3_5")


def cat_caches(caches):
    """Row-concatenate HybridCaches; attention KV is zero-padded to the largest
    capacity (positions past a row's length are never read)."""
    if len(caches) == 1:
        return caches[0]
    cap = max(x.shape[2] for c in caches for x in c.k.values()) if caches[0].k else 0

    def pad(x):
        return F.pad(x, (0, 0, 0, cap - x.shape[2])) if x.shape[2] < cap else x

    cat = lambda key, f: {i: torch.cat([f(getattr(c, key)[i]) for c in caches], 0)  # noqa: E731
                          for i in getattr(caches[0], key)}
    same = lambda x: x  # noqa: E731
    return HybridCache(cat("conv", same), cat("rec", same), cat("k", pad), cat("v", pad),
                       torch.cat([c.lens for c in caches], 0))


class Q35LM(nn.Module):
    """Qwen3_5ForCausalLM with the hooks GdnEagleModel / main_gdn_eagle.py call."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf
        self.hyb = HybridLM(hf)  # plain object: shares hf's modules, registers nothing

    @classmethod
    def from_pretrained(cls, path, dtype=torch.bfloat16):
        return cls(load_qwen35(path, dtype))

    @property
    def cfg(self):
        return self.hf.config

    def hidden(self, input_ids):
        return self.hf.model(input_ids=input_ids, use_cache=False).last_hidden_state

    def logits(self, h):
        # fp32, as lls's main_small_lm.py (SmallLMDraftModel: model(...).logits.float()):
        # the training losses then match its pure_kl anchor numerically, not only in form
        return self.hf.lm_head(h).float()

    def restore_fp32_gates(self):
        """No-op: HF Qwen3.5 keeps no fp32 modules (A_log etc. load in the model dtype),
        so DeepSpeed's bf16 cast leaves the target as the eval loads it."""

    def save_pretrained(self, path):
        self.hf.save_pretrained(path)

    # HybridLM tree interface (GTO)
    def new_tree(self, B):
        return self.hyb.new_tree(B)

    def tree_step(self, cache, buf, tokens, parent):
        return self.hyb.tree_step(cache, buf, tokens, parent)


def _load(m, dtype):
    if isinstance(m, Q35LM):
        return m
    if m in (None, "", "none", "scratch"):
        raise ValueError("the Qwen3.5 pair trains a pretrained draft: give --draftpath")
    return Q35LM.from_pretrained(m, dtype)


class Qwen35PairModel(GdnEagleModel):
    def __init__(self, target_path, draft_path, dtype=torch.bfloat16, gamma=7,
                 top_k_per_depth=(4, 3, 2, 1, 1, 1, 1)):
        nn.Module.__init__(self)
        self.target_model = _load(target_path, dtype)
        for p in self.target_model.parameters():
            p.requires_grad = False
        self.target_model.eval()
        self.draft_model = _load(draft_path, dtype)
        if self.draft_model.cfg.vocab_size != self.target_model.cfg.vocab_size:
            raise ValueError("draft and target vocabularies differ")
        self.aux_layers = []
        self.ref_draft = None
        self.gamma = int(gamma)
        self.top_k_per_depth = list(top_k_per_depth)
        self.register_buffer("paths", tree_paths(self.top_k_per_depth), persistent=False)

    def init_ref_draft(self, path, dtype=torch.bfloat16):
        """Frozen copy of the initial draft: GTO's reference policy."""
        ref = _load(path, dtype)
        for p in ref.parameters():
            p.requires_grad = False
        dev = next(self.draft_model.parameters()).device
        self.ref_draft = ref.to(dev).eval()

    # ---------------- teacher-forced passes ----------------

    @torch.no_grad()
    def target_features(self, input_ids, states=None, want_state=False):
        if states is not None or want_state:
            raise NotImplementedError("Qwen3.5 pair: incremental decoding lives in eval_qwen35_tree.py")
        return self.target_model.hidden(input_ids), None, None

    def draft_tf(self, input_ids, aux, draft=None):
        return (draft or self.draft_model).hidden(input_ids)

    @staticmethod
    def aligned(d, h):
        return d.logits(h)

    @staticmethod
    def aligned_mask(loss_mask):
        return loss_mask

    # ---------------- draft trees (GTO) ----------------

    @torch.no_grad()
    def draft_contexts(self, d, input_ids, aux, b, rows):
        """HybridCache of len(rows) rows (row j: draft state after tokens 0..rows[j]
        of sequence b), None, and the root logits [C, V] at rows[j] (predicting token
        rows[j] + 1). rows ascending."""
        if rows != sorted(rows):
            raise ValueError("rows must be ascending")
        ids = input_ids[b].tolist()
        hy = d.hyb
        cache = hy.new_cache(1, rows[-1] + 2)
        snaps, lgs, t = [], [], 0
        for r in rows:
            if r >= t:
                lgs.append(hy.commit(cache, [ids[t:r + 1]]))
                t = r + 1
            else:  # repeated row
                lgs.append(lgs[-1])
            snaps.append(HybridCache(dict(cache.conv), dict(cache.rec),
                                     {i: x.clone() for i, x in cache.k.items()},
                                     {i: x.clone() for i, x in cache.v.items()},
                                     cache.lens.clone()))
        return cat_caches(snaps), None, torch.cat(lgs, 0)

    @torch.no_grad()
    def expand_topk_tree(self, d, state, hid, root_logits, top_k):
        """Deterministic top-k tree from the C contexts of HybridCache `state`.
        Returns nodes [C, n_nodes] (tree_paths layout: depth-major, child c of
        node j at index j * k + c within its depth) and leaf path scores [C, P]
        (sums of draft log-probs)."""
        C = root_logits.size(0)
        sc, tok = F.log_softmax(root_logits.float(), -1).topk(top_k[0], dim=-1)
        toks = [tok]
        buf = d.new_tree(C)
        prev_start = 0
        for dd in range(1, len(top_k)):
            n_in = toks[-1].size(1)
            if dd == 1:
                par = torch.full((C, n_in), -1, dtype=torch.long, device=tok.device)
            else:
                par = (prev_start + torch.arange(n_in, device=tok.device) // top_k[dd - 1]
                       ).expand(C, n_in).contiguous()
            prev_start = buf.N
            lg = d.tree_step(state, buf, toks[-1], par)                    # [C, n_in, V]
            csc, ctok = F.log_softmax(lg.float(), -1).topk(top_k[dd], dim=-1)
            sc = (sc.unsqueeze(-1) + csc).reshape(C, -1)
            toks.append(ctok.reshape(C, -1))
        return torch.cat(toks, dim=1), sc

    @torch.no_grad()
    def gto_trees(self, d, input_ids, aux, groups, group_len, top_k):
        """All groups' trees from one chained context pass per sequence, expanded
        as one batch (same trees as GdnEagleModel.gto_trees' group-at-a-time loop)."""
        by_b = {}
        for b, i in groups:
            by_b.setdefault(b, []).extend(range(i, i + group_len))
        ctx = {}
        for b, rows in by_b.items():
            st, _, lg = self.draft_contexts(d, input_ids, None, b, rows)
            ctx[b] = (st, lg, 0)
        sel_st, sel_lg = [], []
        for b, i in groups:
            st, lg, used = ctx[b]
            idx = torch.arange(used, used + group_len, device=lg.device)
            ctx[b] = (st, lg, used + group_len)
            sel_st.append(st.select(idx))
            sel_lg.append(lg[idx])
        return self.expand_topk_tree(d, cat_caches(sel_st), None, torch.cat(sel_lg, 0), top_k)
