"""EAGLE-style GDN draft for a Gated DeltaNet target (the SpecLA model pair:
m-a-p/1.3B-100B-GatedDeltaNet-pure + one GDN draft layer), and the chain
baselines used to train it: teacher-forced KL, D-PACE, D-PAL and GTO.

Draft (GdnEagleDraft), EAGLE-3 layout with a GDN mixer in place of attention:
  hid_t = fc(cat(target hidden states at aux_layers, position t))   [teacher forced]
  x_t   = cat(RMSNorm(embed(x_{t+1})), RMSNorm(hid_t))              [2H]
  h_t   = hid_t + GDN(x_t; draft state);  h_t += MLP(RMSNorm(h_t))
  logits = target lm_head(RMSNorm(h_t))
Slot t predicts x_{t+2}, the token target row t+1 predicts. Deeper tree
steps feed the parent's h instead of fc(target features) and continue the
parent's recurrent state. Embedding and lm_head are the target's (frozen,
not saved with the draft).

Training is teacher forced throughout: one target pass gives the aux
features and target logits, one draft pass gives every slot. The losses
use dpace_loss's aligned layout: row i of both logit tensors predicts token
i + 1; the draft's row i is slot i - 1, so row 0 is masked. Depth-k windows
therefore score the draft on target features; at inference depth >= 2 runs
on the draft's own features (the same approximation as the gpt-oss
eagle3_tf_* rows).

Losses (forward(mode=...)):
  tf_kl  KL(p || q) at T=1 on every supervised row (the "KL" row and the warm start)
  dpace  dpace_loss: D-PACE position weights from q(target argmax), CE on it
  dpal   dpal_loss: D-PAL overlap weights, local loss --dpal_local (kl default)
  gto    tf_kl + gto_coef * GTO (Hu et al. 2025) PPO loss; the trees are
         expanded with the GDN draft's recurrent state, reference = frozen
         initial draft. Port of SmallLMTreeV2Model._gto_loss.
"""

import json
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdn_lm import (GatedMLP, GDNAttention, GdnLM, RMSNorm, load_safetensors_dir, mlp_size,
                    state_index)
from small_lm_tree_v2_model import dpace_loss, dpal_loss


def default_aux_layers(n_layers):
    return [2, n_layers // 2, n_layers - 2]


def draft_config_from_target(tcfg, aux_layers=None):
    n = int(tcfg["num_hidden_layers"])
    return {
        "architecture": "GdnEagleDraft",
        "hidden_size": tcfg["hidden_size"], "target_hidden_size": tcfg["hidden_size"],
        "num_heads": tcfg["num_heads"], "head_dim": tcfg["head_dim"],
        "expand_v": tcfg.get("expand_v", 1), "conv_size": tcfg.get("conv_size", 4),
        "norm_eps": tcfg.get("norm_eps", 1e-6), "intermediate_size": mlp_size(tcfg),
        "allow_neg_eigval": tcfg.get("allow_neg_eigval", False),
        "vocab_size": tcfg["vocab_size"],
        "aux_layers": list(aux_layers or default_aux_layers(n)),
    }


class GdnEagleDraft(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = dict(cfg)
        H = int(cfg["hidden_size"])
        Ht = int(cfg.get("target_hidden_size") or H)
        eps = cfg.get("norm_eps", 1e-6)
        self.fc = nn.Linear(len(cfg["aux_layers"]) * Ht, H, bias=False)
        self.input_norm = RMSNorm(H, eps)
        self.hidden_norm = RMSNorm(H, eps)
        self.attn = GDNAttention(H, cfg["num_heads"], cfg["head_dim"], cfg.get("expand_v", 1),
                                 cfg.get("conv_size", 4), eps,
                                 cfg.get("allow_neg_eigval", False), in_size=2 * H)
        self.mlp_norm = RMSNorm(H, eps)
        self.mlp = GatedMLP(H, int(cfg["intermediate_size"]))
        self.norm = RMSNorm(H, eps)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        self._embed = None
        self._lm_head = None

    @property
    def dtype(self):
        return self.fc.weight.dtype

    def attach(self, embed, lm_head):
        # The target owns (and freezes) these; not submodules, not saved.
        object.__setattr__(self, "_embed", embed)
        object.__setattr__(self, "_lm_head", lm_head)

    def embed(self, ids):
        return self._embed(ids).to(self.dtype)

    def feature(self, aux):
        return self.fc(aux.to(self.dtype))

    def step(self, emb, hid, state=None, want_state=False):
        """emb, hid [B, T, H] -> h [B, T, H], state (list with one layer dict)."""
        x = torch.cat([self.input_norm(emb), self.hidden_norm(hid)], dim=-1)
        a, st = self.attn(x, None if state is None else state[0], want_state)
        h = hid + a
        h = h + self.mlp(self.mlp_norm(h))
        return h, ([st] if want_state else None)

    def logits(self, h):
        return self._lm_head(self.norm(h)).float()

    def save_pretrained(self, path):
        from safetensors.torch import save_file
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.config, f, indent=2)
        sd = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(sd, os.path.join(path, "model.safetensors"))

    @classmethod
    def from_pretrained(cls, path, dtype=torch.bfloat16):
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        model = cls(cfg)
        missing, unexpected = model.load_state_dict(load_safetensors_dir(path), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"GDN draft {path}: missing={missing} unexpected={unexpected}")
        return model.to(dtype)


def tree_paths(top_k):
    """Root-to-leaf node indices [P, gamma] of the full top-k tree in the
    depth-major, parent-major layout expand_topk_tree returns."""
    counts, starts = [], []
    n = 1
    for k in top_k:
        starts.append(sum(counts))
        n *= k
        counts.append(n)
    paths = []
    for leaf in range(counts[-1]):
        idx, j = [], leaf
        for d in range(len(top_k) - 1, -1, -1):
            idx.append(starts[d] + j)
            j //= top_k[d]
        paths.append(idx[::-1])
    return torch.tensor(paths, dtype=torch.long)


class GdnEagleModel(nn.Module):
    def __init__(self, target_path, draft_path=None, aux_layers=None, dtype=torch.bfloat16,
                 gamma=7, top_k_per_depth=(4, 3, 2, 1, 1, 1, 1)):
        super().__init__()
        self.target_model = GdnLM.from_pretrained(target_path, dtype)
        self.target_model.restore_fp32_gates()
        for p in self.target_model.parameters():
            p.requires_grad = False
        self.target_model.eval()
        tcfg = self.target_model.config
        if draft_path in (None, "", "none", "scratch"):
            self.draft_model = GdnEagleDraft(draft_config_from_target(tcfg, aux_layers)).to(dtype)
        else:
            self.draft_model = GdnEagleDraft.from_pretrained(draft_path, dtype)
            if aux_layers and list(aux_layers) != list(self.draft_model.config["aux_layers"]):
                raise ValueError(f"aux_layers {aux_layers} != draft's "
                                 f"{self.draft_model.config['aux_layers']}")
        self.aux_layers = list(self.draft_model.config["aux_layers"])
        self.draft_model.attach(self.target_model.model.embeddings, self.target_model.lm_head)
        self.ref_draft = None
        self.gamma = int(gamma)
        self.top_k_per_depth = list(top_k_per_depth)
        self.register_buffer("paths", tree_paths(self.top_k_per_depth), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.target_model.eval()
        if self.ref_draft is not None:
            self.ref_draft.eval()
        return self

    def init_ref_draft(self, path, dtype=torch.bfloat16):
        """Frozen copy of the initial draft: GTO's reference policy."""
        ref = GdnEagleDraft.from_pretrained(path, dtype) if path not in (None, "", "none", "scratch") \
            else GdnEagleDraft(dict(self.draft_model.config)).to(dtype)
        if path in (None, "", "none", "scratch"):
            ref.load_state_dict(self.draft_model.state_dict())
        for p in ref.parameters():
            p.requires_grad = False
        ref.attach(self.target_model.model.embeddings, self.target_model.lm_head)
        self.ref_draft = ref.eval()

    # ---------------- shared passes ----------------

    @torch.no_grad()
    def target_features(self, input_ids, states=None, want_state=False):
        out = self.target_model(input_ids, states=states, want_state=want_state,
                                output_hidden_states=True)
        hs = out["hidden_states"]
        aux = torch.cat([hs[i] for i in self.aux_layers], dim=-1)
        return out["hidden"], aux, out["states"]

    def draft_tf(self, input_ids, aux, draft=None):
        """Draft over every slot t (embed x_{t+1}, fc(aux_t)) -> h [B, L, H]."""
        d = draft or self.draft_model
        nxt = torch.cat([input_ids[:, 1:], input_ids[:, :1] * 0], dim=1)
        h, _ = d.step(d.embed(nxt), d.feature(aux))
        return h

    @staticmethod
    def aligned(d, h):
        """[B, L, V]: row i = draft slot i - 1 (predicts token i + 1); row 0 = 0."""
        z = d.logits(h[:, :-1])
        return torch.cat([z.new_zeros(z.size(0), 1, z.size(-1)), z], dim=1)

    @staticmethod
    def aligned_mask(loss_mask):
        lm = loss_mask.clone()
        lm[:, :2] = 0  # row 0 has no draft prediction
        return lm

    # ---------------- training ----------------

    def forward(self, input_ids, attention_mask, loss_mask, mode="tf_kl", gamma=None,
                dpace_alpha=0.5, dpal_rho=0.3, dpal_local="kl", loss_temperature=1.0,
                gto_coef=1.0, path_topk=4, **_):
        gamma = int(gamma or self.gamma)
        d = self.draft_model
        with torch.no_grad():
            hid_t, aux, _ = self.target_features(input_ids)
            tgt = self.target_model.logits(hid_t)                       # [B, L, V]
            del hid_t
        drf_h = self.draft_tf(input_ids, aux)
        dz = self.aligned(d, drf_h)
        lm = self.aligned_mask(loss_mask)
        mask = lm[:, 1:].bool()
        mf = mask.float()
        n_sup = mf.sum().clamp(min=1.0)
        metrics = {}
        with torch.no_grad():
            lp = F.log_softmax(tgt[:, :-1], dim=-1)
            lq = F.log_softmax(dz[:, :-1].detach(), dim=-1)
            kl_rows = (lp.exp() * (lp - lq)).sum(-1)
            kl_val = (kl_rows * mf).sum() / n_sup
            u = tgt[:, :-1].argmax(-1)
            hit = (lq.argmax(-1) == u) & mask
            acc0 = hit.float().sum() / n_sup
            Lm = hit.size(1)
            hp = F.pad(hit, (0, gamma))
            win = torch.stack([hp[:, j:j + Lm] for j in range(gamma)], -1)
            tau = (win.long().cumprod(-1).sum(-1).float() * mf).sum() / n_sup
            del lp, lq

        if mode in ("tf_kl", "gto"):
            lp = F.log_softmax(tgt[:, :-1], dim=-1)
            lq = F.log_softmax(dz[:, :-1], dim=-1)
            ce_rows = -(lp.exp() * lq).sum(-1)                           # grad = KL's
            loss = (ce_rows * mf).sum() / n_sup
            del lp, lq
            if mode == "gto" and self.training:
                gl, gr = self._gto_loss(input_ids, aux, dz, tgt, lm, path_topk, gamma)
                loss = loss + gto_coef * gl
                metrics["gto_loss"], metrics["gto_reward"] = float(gl.detach()), gr
        elif mode == "dpace":
            loss = dpace_loss(dz, tgt, nn.Identity(), nn.Identity(), lm, gamma, dpace_alpha)
        elif mode == "dpal":
            loss, alpha_mean = dpal_loss(dz, tgt, lm, gamma, rho=dpal_rho, local=dpal_local,
                                         temperature=loss_temperature, labels=input_ids)
            metrics["dpal_alpha"] = float(alpha_mean)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        vals = torch.stack([loss.detach().float(), kl_val.float(), acc0.float(), tau.float()]).tolist()
        metrics.update({
            "total_loss": vals[0], "kl_loss": vals[1], "dense_loss": vals[0],
            "eal_mean": vals[3], "eal_loss": 0.0, "aux_loss": 0.0, "top1_acc": vals[2],
            "num_anchors": int(mf.sum().item()), "tree_nodes": 0,
        })
        return loss, loss.detach(), metrics

    # ---------------- draft trees (GTO + eval) ----------------

    def draft_step_nodes(self, d, ctx_state, ctx_hid, parent_rows, tokens):
        """One draft step for N nodes: node j continues context row parent_rows[j]
        with its own token. Returns (state rows [N], h [N, H], logits [N, V])."""
        st = state_index(ctx_state, parent_rows)
        hd = ctx_hid.index_select(0, parent_rows)
        h, st2 = d.step(d.embed(tokens.view(-1, 1)), hd.unsqueeze(1), st, want_state=True)
        h = h[:, 0]
        return st2, h, d.logits(h)

    @torch.no_grad()
    def expand_topk_tree(self, d, state, hid, root_logits, top_k):
        """Deterministic top-k tree from C contexts. Returns nodes [C, n_nodes]
        (layout of tree_paths) and leaf path scores [C, P] (sum of log-probs)."""
        C = root_logits.size(0)
        sc, tok = F.log_softmax(root_logits.float(), -1).topk(top_k[0], dim=-1)
        toks = [tok]
        ctx_state, ctx_hid = state, hid
        parent_rows = torch.arange(C, device=tok.device).repeat_interleave(top_k[0])
        for dd in range(1, len(top_k)):
            n_in = toks[-1].size(1)
            st2, h, lg = self.draft_step_nodes(d, ctx_state, ctx_hid, parent_rows,
                                               toks[-1].reshape(-1))
            csc, ctok = F.log_softmax(lg, -1).topk(top_k[dd], dim=-1)   # [C*n_in, k]
            sc = (sc.reshape(-1, 1) + csc).reshape(C, -1)
            toks.append(ctok.reshape(C, -1))
            ctx_state, ctx_hid = st2, h
            parent_rows = torch.arange(C * n_in, device=tok.device).repeat_interleave(top_k[dd])
        return torch.cat(toks, dim=1), sc

    @torch.no_grad()
    def draft_contexts(self, d, input_ids, aux, b, rows):
        """Draft state / hidden / logits after slot r - 1 for each aligned row r
        (ascending, one sequence b): the context the tree at row r starts from."""
        slots = [r - 1 for r in rows]
        s0 = slots[0]
        ids = input_ids[b:b + 1]
        nxt = torch.cat([ids[:, 1:], ids[:, :1] * 0], dim=1)
        emb_all, hid_all = d.embed(nxt), d.feature(aux[b:b + 1])
        state = None
        if s0 > 0:
            _, state = d.step(emb_all[:, :s0], hid_all[:, :s0], None, want_state=True)
        states, hs = [], []
        t = s0
        for s in slots:
            while t <= s:
                h, state = d.step(emb_all[:, t:t + 1], hid_all[:, t:t + 1], state, want_state=True)
                t += 1
            states.append(state)
            hs.append(h[:, 0])
        cat_state = [{"h": torch.cat([st[0]["h"] for st in states], 0),
                      "conv": tuple(torch.cat([st[0]["conv"][j] for st in states], 0)
                                    for j in range(3))}]
        hid = torch.cat(hs, 0)
        return cat_state, hid, d.logits(hid)

    @torch.no_grad()
    def gto_trees(self, d, input_ids, aux, groups, group_len, top_k):
        """GTO's top-k trees at the group_len rows of every group (b, i), in group
        order: nodes [N, n_nodes], leaf path scores [N, P]. One group at a time;
        GlaPairModel overrides this with a batched, CUDA-graphed version."""
        nodes, scs = [], []
        for b, i in groups:
            st, hd, lg = self.draft_contexts(d, input_ids, aux, b, list(range(i, i + group_len)))
            n_, s_ = self.expand_topk_tree(d, st, hd, lg, top_k)
            nodes.append(n_)
            scs.append(s_)
        return torch.cat(nodes, 0), torch.cat(scs, 0)

    def _gto_loss(self, input_ids, aux, dz, tgt, lm, path_topk, gamma, n_groups=2,
                  group_len=4, eps=0.2):
        """GTO on the teacher-forced sequence (SmallLMTreeV2Model._gto_loss with
        GDN draft trees). Per sequence, n_groups random non-overlapping runs of
        group_len supervised rows; at each row the current and the reference
        draft expand their top-k trees; reward = logsumexp of the kept paths'
        greedy accept lengths (current) minus the reference's (path_topk 0 =
        all paths); the policy
        log-prob is that of the target-argmax tokens along the best current
        path's accepted part. PPO-clipped, group-normalized advantages."""
        if self.ref_draft is None:
            raise RuntimeError("mode gto needs init_ref_draft()")
        top_k = self.top_k_per_depth
        mask = lm[:, 1:].bool()
        B, Lm = mask.shape
        dev = dz.device
        mask_c = mask.cpu().numpy()
        groups = []
        for b in range(B):
            ok = [i for i in range(1, Lm - group_len + 1) if mask_c[b, i:i + group_len].all()]
            random.shuffle(ok)
            chosen = []
            for i in ok:
                if all(abs(i - j) >= group_len for j in chosen):
                    chosen.append(i)
                if len(chosen) == n_groups:
                    break
            groups += [(b, i) for i in sorted(chosen)]
        zero = dz.sum() * 0.0
        if not groups:
            return zero, 0.0
        rows = [b for b, i in groups for _ in range(group_len)]
        cols = [i + j for b, i in groups for j in range(group_len)]
        u = tgt[:, :-1].argmax(-1)                                         # [B, Lm]
        offs = torch.arange(gamma, device=dev)
        r_t = torch.as_tensor(rows, device=dev)
        c_t = torch.as_tensor(cols, device=dev)
        p = c_t.view(-1, 1) + offs
        inside = p < Lm
        p = p.clamp(max=Lm - 1)
        bb = r_t.view(-1, 1).expand_as(p)
        gold = u[bb, p]
        valid = inside & mask[bb, p]
        n_paths = self.paths.size(0)
        k_paths = n_paths if int(path_topk) <= 0 else min(int(path_topk), n_paths)
        with torch.no_grad():
            dz_ref = self.aligned(self.ref_draft, self.draft_tf(input_ids, aux, self.ref_draft))
            res = {}
            for tag, d in (("cur", self.draft_model), ("ref", self.ref_draft)):
                nodes, sc = self.gto_trees(d, input_ids, aux, groups, group_len, top_k)
                chosen = self.paths[sc.topk(k_paths, dim=-1).indices]           # [N, k, gamma]
                path_tok = nodes.gather(1, chosen.reshape(nodes.size(0), -1)).view(-1, k_paths, gamma)
                match = (path_tok == gold.unsqueeze(1)) & valid.unsqueeze(1)
                res[tag] = match.long().cumprod(-1).sum(-1).float()             # [N, k]
            reward = torch.logsumexp(res["cur"], -1) - torch.logsumexp(res["ref"], -1)
            acc = res["cur"].max(-1).values.long()
        live = (offs.view(1, -1) < acc.view(-1, 1)).float()

        def seq_logp(z):
            lq = F.log_softmax(z[bb, p].float(), -1)
            return (lq.gather(-1, gold.unsqueeze(-1)).squeeze(-1) * live).sum(-1)

        logp = seq_logp(dz)
        with torch.no_grad():
            logp_ref = seq_logp(dz_ref)
        losses, rewards = [], []
        for g in range(len(groups)):
            sl = slice(g * group_len, (g + 1) * group_len)
            keep = acc[sl] >= 1
            if int(keep.sum()) < 2:
                continue
            rw = reward[sl][keep]
            adv = ((rw - rw.mean()) / (rw.std() + 1e-6)).clamp(-5.0, 5.0)
            ratio = torch.exp((logp[sl][keep] - logp_ref[sl][keep]).clamp(-10.0, 10.0)).clamp(0.1, 10.0)
            obj = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
            losses.append(-obj.mean())
            rewards.append(rw.mean())
        if not losses:
            return zero, 0.0
        return torch.stack(losses).mean(), float(torch.stack(rewards).mean())

    # ---------------- incremental decoding (eval) ----------------

    @torch.no_grad()
    def prefill(self, ids):
        """ids [1, n] (n >= 2). Carry: target state after ids, target logits for
        x_n, aux feature at n - 1, draft state after slot n - 2 with its output h
        and logits (the draft's guess for x_n)."""
        d = self.draft_model
        hid, aux, tst = self.target_features(ids, want_state=True)
        dh, dst = d.step(d.embed(ids[:, 1:]), d.feature(aux[:, :-1]), None, want_state=True)
        return {"tst": tst, "z": self.target_model.logits(hid[:, -1])[0], "f": aux[:, -1:],
                "dst": dst, "dh": dh[:, -1], "droot": d.logits(dh[:, -1])[0]}

    @torch.no_grad()
    def commit(self, carry, new_tokens):
        """Advance the carry over the accepted tokens + correction."""
        d = self.draft_model
        y = torch.tensor([new_tokens], device=carry["z"].device, dtype=torch.long)
        hid, aux, tst = self.target_features(y, states=carry["tst"], want_state=True)
        feats = torch.cat([carry["f"], aux[:, :-1]], dim=1)
        dh, dst = d.step(d.embed(y), d.feature(feats), carry["dst"], want_state=True)
        return {"tst": tst, "z": self.target_model.logits(hid[:, -1])[0], "f": aux[:, -1:],
                "dst": dst, "dh": dh[:, -1], "droot": d.logits(dh[:, -1])[0]}

    @torch.no_grad()
    def target_path_logits(self, states, path_tokens):
        """Target logits along R padded paths [R, Tm] from per-row states."""
        out = self.target_model(path_tokens, states=states)
        return self.target_model.logits(out["hidden"])
