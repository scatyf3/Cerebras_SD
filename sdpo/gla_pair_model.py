"""Chain baselines (teacher-forced KL, D-PACE, D-PAL, GTO) for the GLA model pair:
a standalone GLA draft LM (fla-hub/gla-340M-15B or a fine-tune of it) for a GLA
target (fla-hub/gla-2.7B-100B), both sdpo/gla_lm.GLALM.

GlaPairModel reuses GdnEagleModel's forward and GTO loss unchanged and replaces
only the model-specific hooks:
  target_features  target hidden states (no aux features: the draft is a full LM)
  draft_tf         draft hidden states, teacher forced over the whole sequence
  aligned          draft logits; row t predicts token t + 1, the same row as the
                   target's (no EAGLE slot shift), so every supervised row counts
  draft_contexts   draft recurrent state after rows 0..r (chained stateful
                   forwards over the sequence) + the root logits of row r
  expand_topk_tree the deterministic top-k tree from those states with the
                   SpecLA tree interface (GLALM.tree_step: tree-masked, from the
                   committed state), in tree_paths' depth-major layout
so the GTO trees are the trees the eval (eval_gla_tree.py) drafts.
Trained by sdpo/main_gdn_eagle.py, which picks this class for a GLA target.

GTO tree expansion (gto_trees), GLA_GTO_IMPL = loop | batch | graph (default
graph on CUDA, batch elsewhere), the Qwen GTO speedups ported to GLA:
  loop   GdnEagleModel.gto_trees: one group at a time, each group's contexts
         from a fresh prefix pass, _tree_meta's per-node loop (a host sync per node)
  batch  every group's contexts from ONE chained prefix pass per sequence, all
         trees expanded as one batch, the fixed tree's ancestor mask precomputed
         (static tree attention mask: no per-node loop, no host syncs)
  graph  batch, with the tree expansion captured once per (draft, #contexts) as
         a CUDA graph and replayed (the draft's weights are updated in place, so
         the graph sees the current draft)
All three expand the same trees from the same states.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdn_eagle_model import GdnEagleModel, tree_paths
from gla_lm import GLACache, GLALM


def _load(m, dtype):
    if isinstance(m, GLALM):
        return m
    if m in (None, "", "none", "scratch"):
        raise ValueError("the GLA pair trains a pretrained draft: give --draftpath")
    return GLALM.from_pretrained(m, dtype)


class GlaPairModel(GdnEagleModel):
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
        self._static = {}
        self._graphs = {}

    def init_ref_draft(self, path, dtype=torch.bfloat16):
        """Frozen copy of the initial draft: GTO's reference policy."""
        if isinstance(path, GLALM) or path not in (None, "", "none", "scratch"):
            ref = _load(path, dtype)
        else:
            ref = GLALM(dict(self.draft_model.config)).to(dtype)
            ref.load_state_dict(self.draft_model.state_dict())
        for p in ref.parameters():
            p.requires_grad = False
        self.ref_draft = ref.eval()

    # ---------------- teacher-forced passes ----------------

    @torch.no_grad()
    def target_features(self, input_ids, states=None, want_state=False):
        out = self.target_model(input_ids, states=states, want_state=want_state,
                                return_logits=False)
        return out["hidden"], None, out["states"]

    def draft_tf(self, input_ids, aux, draft=None):
        d = draft or self.draft_model
        return d(input_ids, return_logits=False)["hidden"]

    @staticmethod
    def aligned(d, h):
        return d.logits(h)

    @staticmethod
    def aligned_mask(loss_mask):
        return loss_mask

    # ---------------- draft trees (GTO) ----------------

    @torch.no_grad()
    def draft_contexts(self, d, input_ids, aux, b, rows):
        """GLACache of len(rows) rows (row j: draft state after tokens 0..rows[j]
        of sequence b), hidden and logits of rows[j] (the tree root's
        distribution, predicting token rows[j] + 1). rows ascending."""
        ids = input_ids[b:b + 1]
        L = len(d.model.layers)
        states, t, parts, hs = None, 0, [], []
        for r in rows:
            out = d(ids[:, t:r + 1], states=states, want_state=True, return_logits=False)
            states, t = out["states"], r + 1
            parts.append(states)
            hs.append(out["hidden"][:, -1])
        rec = {i: torch.cat([s[i] for s in parts], 0) for i in range(L)}
        lens = torch.tensor([r + 1 for r in rows], device=ids.device)
        hid = torch.cat(hs, 0)
        return GLACache(rec, lens), hid, d.logits(hid)

    @torch.no_grad()
    def expand_topk_tree(self, d, state, hid, root_logits, top_k):
        """Deterministic top-k tree from the C contexts of GLACache `state`.
        Returns nodes [C, n_nodes] (tree_paths layout: depth-major, child
        c of node j at index j * k + c within its depth) and leaf path scores
        [C, P] (sums of draft log-probs)."""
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
                       ).expand(C, n_in)
            prev_start = buf.N
            lg = d.tree_step(state, buf, toks[-1], par)                    # [C, n_in, V]
            csc, ctok = F.log_softmax(lg.float(), -1).topk(top_k[dd], dim=-1)
            sc = (sc.unsqueeze(-1) + csc).reshape(C, -1)
            toks.append(ctok.reshape(C, -1))
        return torch.cat(toks, dim=1), sc

    # ---------------- fast GTO trees (batched, static mask, CUDA graph) ----------------

    def gto_trees(self, d, input_ids, aux, groups, group_len, top_k):
        dev = input_ids.device
        impl = os.environ.get("GLA_GTO_IMPL", "graph" if dev.type == "cuda" else "batch")
        if impl == "loop":
            return super().gto_trees(d, input_ids, aux, groups, group_len, top_k)
        st, _, lg = self.gto_contexts(d, input_ids, groups, group_len)
        if impl == "graph" and dev.type == "cuda":
            return self._graph_expand(d, st, lg, tuple(top_k))
        return self.expand_static(d, st, lg, tuple(top_k))

    @torch.no_grad()
    def gto_contexts(self, d, input_ids, groups, group_len):
        """Contexts of every row of every group (b, i), in group order, from one
        chained stateful pass per sequence (draft_contexts with all of b's rows)."""
        by_b = {}
        for b, i in groups:
            by_b.setdefault(b, []).extend(range(i, i + group_len))
        out = {}
        for b, rows in by_b.items():
            if rows != sorted(rows):
                raise ValueError("groups of a sequence must be ascending")
            st, hd, lg = self.draft_contexts(d, input_ids, None, b, rows)
            out[b] = (st, hd, lg, 0)
        rec_parts, len_parts, hid_parts, lg_parts = [], [], [], []
        for b, i in groups:
            st, hd, lg, used = out[b]
            sl = slice(used, used + group_len)
            out[b] = (st, hd, lg, used + group_len)
            rec_parts.append({k: v[sl] for k, v in st.rec.items()})
            len_parts.append(st.lens[sl])
            hid_parts.append(hd[sl])
            lg_parts.append(lg[sl])
        rec = {k: torch.cat([p[k] for p in rec_parts], 0) for k in rec_parts[0]}
        return (GLACache(rec, torch.cat(len_parts, 0)), torch.cat(hid_parts, 0),
                torch.cat(lg_parts, 0))

    def _static_meta(self, top_k, dev):
        """Ancestor-or-self mask [n_fed, n_fed] and depth [n_fed] of the nodes the
        expansion feeds (depths 0 .. len(top_k) - 2, tree_paths layout)."""
        key = (top_k, str(dev))
        if key not in self._static:
            counts, n = [], 1
            for k in top_k[:-1]:
                n *= k
                counts.append(n)
            parent, depth, start = [], [], 0
            for dd, c in enumerate(counts):
                for j in range(c):
                    parent.append(-1 if dd == 0 else start - counts[dd - 1] + j // top_k[dd])
                    depth.append(dd)
                start += c
            N = len(parent)
            anc = torch.zeros(N, N, dtype=torch.bool)
            for i, p in enumerate(parent):
                if p >= 0:
                    anc[i] = anc[p]
                anc[i, i] = True
            self._static[key] = (anc.to(dev), torch.tensor(depth, device=dev), counts)
        return self._static[key]

    @torch.no_grad()
    def expand_static(self, d, state, root_logits, top_k):
        """expand_topk_tree with the precomputed mask of the fixed tree shape."""
        C = root_logits.size(0)
        anc_full, depth, counts = self._static_meta(tuple(top_k), root_logits.device)
        sc, tok = F.log_softmax(root_logits.float(), -1).topk(top_k[0], dim=-1)
        toks = [tok]
        buf = d.new_tree(C)
        N = 0
        for dd in range(1, len(top_k)):
            N += counts[dd - 1]
            meta = (anc_full[:N, :N].expand(C, N, N),
                    state.lens[:, None] + depth[:N][None, :])
            lg = d.tree_step(state, buf, toks[-1], None, meta=meta)          # [C, n_in, V]
            csc, ctok = F.log_softmax(lg.float(), -1).topk(top_k[dd], dim=-1)
            sc = (sc.unsqueeze(-1) + csc).reshape(C, -1)
            toks.append(ctok.reshape(C, -1))
        return torch.cat(toks, dim=1), sc

    @torch.no_grad()
    def _graph_expand(self, d, state, root_logits, top_k):
        C = root_logits.size(0)
        key = (id(d), C, top_k)
        g = self._graphs.get(key)
        if g is None:
            s_rec = {k: v.clone() for k, v in state.rec.items()}
            s_len = state.lens.clone()
            s_lg = root_logits.clone()
            s_state = GLACache(s_rec, s_len)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.expand_static(d, s_state, s_lg, top_k)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.expand_static(d, s_state, s_lg, top_k)
            g = self._graphs[key] = (graph, s_rec, s_len, s_lg, out)
        graph, s_rec, s_len, s_lg, out = g
        for k, v in state.rec.items():
            s_rec[k].copy_(v)
        s_len.copy_(state.lens)
        s_lg.copy_(root_logits)
        graph.replay()
        return out[0].clone(), out[1].clone()
