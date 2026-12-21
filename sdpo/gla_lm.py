"""Gated Linear Attention LM (fla-hub/gla-*) in plain PyTorch with explicit state.

Loads fla ``GLAForCausalLM`` checkpoints such as fla-hub/gla-340M-15B and
fla-hub/gla-2.7B-100B without fla's HF model class (fla 0.6.1's models target an
older transformers than the cerebras-sd venv). Parameter names match fla's.
The math follows fla's GatedLinearAttention layer for the released configs
(use_short_conv=False, feature_map=None, use_output_gate=True, use_gv=False):
    q, k, v = q_proj(x), k_proj(x), v_proj(x)               per head [K], [K], [V]
    g      = logsigmoid(gk_proj(x)) / gate_logit_normalizer  (per-key-dim log decay)
    S_t    = diag(exp(g_t)) S_{t-1} + k_t v_t^T               [K, V]
    o_t    = scale * S_t^T q_t,  scale = K ** -0.5
    out    = o_proj(RMSNorm(o) * w * silu(g_proj(x)))
The recurrence runs on fla's Triton chunk_gla on CUDA and on a naive loop
elsewhere (CPU tests). GLA_BACKEND=naive forces the reference path on GPU.

Three entry points share the weights:
  * forward(input_ids, attention_mask=None)  -> .logits    (HF-style, training).
    Right padding only: a causal model's real tokens never see later pads.
  * forward(input_ids, states=..., want_state=True) -> ["hidden"], ["states"]
    (stateful, regen; same contract as gdn_lm.GdnLM).
  * new_cache / commit / new_tree / tree_step / commit_tree: the SpecLA tree
    interface of qwen35_pair.HybridLM (eval_qwen35_tree.decode_batch). GLA has
    no short conv and no positions, so a tree node only needs the committed
    state S0 and its ancestors:
        G_i = sum of g over i's ancestors-or-self             [K] per head
        o_i = scale * (S0^T (q_i * e^{G_i})
                       + sum_{j anc-or-self} (sum_d q_i,d k_j,d e^{G_i,d - G_j,d}) v_j)
    and committing the accepted path ending at a gathers the factors
        S_a = e^{G_a} S0 + sum_{j on path} (k_j * e^{G_a - G_j}) v_j^T.
"""

import glob
import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

_FLA = None


def _fla_chunk():
    global _FLA
    if _FLA is None:
        try:
            from fla.ops.gla import chunk_gla
            _FLA = chunk_gla
        except Exception:  # noqa: BLE001 - fla missing or no Triton
            _FLA = False
    return _FLA or None


def _backend(x):
    want = os.environ.get("GLA_BACKEND", "auto")
    if want == "naive" or not x.is_cuda:
        return "naive"
    if _fla_chunk() is None:
        if want == "fla":
            raise RuntimeError("GLA_BACKEND=fla but fla.ops.gla is not importable")
        return "naive"
    return "fla"


def naive_gla(q, k, v, g, h0=None, scale=None):
    """q, k, g [B,T,H,K]; v [B,T,H,V]; h0 [B,H,K,V]. Returns o [B,T,H,V] (dtype
    of v) and the final state [B,H,K,V] fp32."""
    B, T, H, K = k.shape
    Vd = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    qf, kf, vf, gf = (t.float() for t in (q, k, v, g))
    h = (torch.zeros(B, H, K, Vd, device=v.device, dtype=torch.float32)
         if h0 is None else h0.float())
    outs = []
    for t in range(T):
        h = h * gf[:, t].exp()[..., None] + kf[:, t, ..., None] * vf[:, t, :, None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t] * scale, h))
    o = torch.stack(outs, 1) if T else vf.new_zeros(B, 0, H, Vd)
    return o.to(v.dtype), h


def gla_seq(q, k, v, g, h0=None, want_state=False, scale=None):
    """GLA over T steps from state h0 (None = zeros). Differentiable."""
    if _backend(q) == "naive":
        o, h = naive_gla(q, k, v, g, h0, scale)
        return o, (h if want_state else None)
    o, h = _fla_chunk()(q=q, k=k, v=v, g=g.float(), scale=scale,
                        initial_state=None if h0 is None else h0.float().contiguous(),
                        output_final_state=want_state)
    return o, (h.float() if want_state else None)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class GatedRMSNorm(RMSNorm):
    """fla FusedRMSNormGated (swish): RMSNorm(x) * w * silu(gate)."""

    def forward(self, x, gate):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class GLAAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, H = cfg["hidden_size"], cfg["num_heads"]
        self.num_heads = H
        self.key_dim = round(D * cfg.get("expand_k", 0.5))
        self.value_dim = round(D * cfg.get("expand_v", 1.0))
        self.head_k = self.key_dim // H
        self.head_v = self.value_dim // H
        self.scale = self.head_k ** -0.5
        self.normalizer = float(cfg.get("gate_logit_normalizer", 16))
        low = cfg.get("gate_low_rank_dim", 16)
        self.q_proj = nn.Linear(D, self.key_dim, bias=False)
        self.k_proj = nn.Linear(D, self.key_dim, bias=False)
        self.v_proj = nn.Linear(D, self.value_dim, bias=False)
        self.g_proj = nn.Linear(D, self.value_dim, bias=False)
        self.gk_proj = nn.Sequential(nn.Linear(D, low, bias=False),
                                     nn.Linear(low, self.key_dim, bias=True))
        self.o_proj = nn.Linear(self.value_dim, D, bias=False)
        self.g_norm_swish_gate = GatedRMSNorm(self.head_v, cfg.get("norm_eps", 1e-6))

    def qkvg(self, x):
        """Per-head q, k, v, log-decay g of x [..., D] -> [..., H, K|V]."""
        H = self.num_heads
        q = self.q_proj(x).unflatten(-1, (H, self.head_k))
        k = self.k_proj(x).unflatten(-1, (H, self.head_k))
        v = self.v_proj(x).unflatten(-1, (H, self.head_v))
        g = F.logsigmoid(self.gk_proj(x).float()).unflatten(-1, (H, self.head_k)) / self.normalizer
        return q, k, v, g

    def out(self, o, x):
        o = self.g_norm_swish_gate(o.to(x.dtype), self.g_proj(x).unflatten(-1, (self.num_heads, self.head_v)))
        return self.o_proj(o.flatten(-2))

    def forward(self, x, h0=None, want_state=False, vmask=None):
        """x [B, T, D]. vmask [B, T] (True = real token): masked steps leave the
        state unchanged (g = 0, k = 0)."""
        q, k, v, g = self.qkvg(x)
        if vmask is not None:
            m = vmask[..., None, None]
            g = g * m
            k = k * m.to(k.dtype)
        o, h = gla_seq(q, k, v, g, h0, want_state, self.scale)
        return self.out(o, x), h


class GatedMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def mlp_size(cfg):
    if cfg.get("intermediate_size"):
        return int(cfg["intermediate_size"])
    n = int(cfg["hidden_size"] * cfg.get("hidden_ratio", 4) * 2 / 3)
    return 256 * ((n + 255) // 256)


class GLABlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, eps = cfg["hidden_size"], cfg.get("norm_eps", 1e-6)
        self.attn_norm = RMSNorm(D, eps)
        self.attn = GLAAttention(cfg)
        self.mlp_norm = RMSNorm(D, eps)
        self.mlp = GatedMLP(D, mlp_size(cfg))


class _Body(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(GLABlock(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg.get("norm_eps", 1e-6))


class _Out(dict):
    __getattr__ = dict.get


class GLACache:
    """Committed state of B sequences: rec[layer] [B, H, K, V] fp32, lens [B]."""

    def __init__(self, rec, lens):
        self.rec, self.lens = rec, lens

    def select(self, idx):
        return GLACache({i: t.index_select(0, idx) for i, t in self.rec.items()},
                        self.lens.index_select(0, idx))

    @property
    def B(self):
        return self.lens.numel()


class GLATreeBuf:
    """Factors of the tree nodes of one round (rows B, nodes N), added in
    topological order. anc[b, i, j]: node j is i or an ancestor of i."""

    def __init__(self, B, dev):
        self.N = 0
        self.anc = torch.zeros(B, 0, 0, dtype=torch.bool, device=dev)
        self.pos = torch.zeros(B, 0, dtype=torch.long, device=dev)
        self.f = {}      # layer -> {"k": [B,N,H,K], "v": [B,N,H,V], "g": [B,N,H,K]} fp32


UNSUPPORTED = {"use_short_conv": False, "feature_map": None, "use_output_gate": True,
               "clamp_min": None, "use_gv": False, "attn": None}


class GLALM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        for key, want in UNSUPPORTED.items():
            if cfg.get(key, want) != want:
                raise NotImplementedError(f"GLA config {key}={cfg.get(key)!r} (only {want!r})")
        if cfg.get("num_kv_heads") not in (None, cfg["num_heads"]):
            raise NotImplementedError("grouped GLA heads (num_kv_heads) are not supported")
        self.config = dict(cfg)
        self.cfg = SimpleNamespace(**cfg)
        self.model = _Body(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        if cfg.get("tie_word_embeddings", False):
            self.lm_head.weight = self.model.embeddings.weight

    @property
    def device(self):
        return self.lm_head.weight.device

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def logits(self, h):
        return self.lm_head(h)

    # ---------------- sequence forward ----------------

    def forward(self, input_ids=None, attention_mask=None, states=None, want_state=False,
                vmask=None, return_logits=True, inputs_embeds=None, **_):
        """Returns _Out(logits [B,T,V] (if return_logits), hidden [B,T,D] after the
        final norm, states: per-layer [B,H,K,V] fp32 (if want_state)).
        attention_mask is accepted for HF compatibility and ignored: batches must
        be right padded. vmask [B,T] marks real tokens for state updates."""
        x = self.model.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        new = [] if want_state else None
        for i, blk in enumerate(self.model.layers):
            a, h = blk.attn(blk.attn_norm(x), None if states is None else states[i],
                            want_state, vmask)
            x = x + a
            x = x + blk.mlp(blk.mlp_norm(x))
            if want_state:
                new.append(h)
        hid = self.model.norm(x)
        return _Out(logits=self.logits(hid) if return_logits else None, hidden=hid, states=new)

    def restore_fp32_gates(self):
        """GdnLM API compatibility (GLA keeps no fp32-only parameters)."""

    # ---------------- SpecLA decoding API (qwen35_pair.HybridLM contract) ----------------

    def new_cache(self, B, cap=None):
        dev = self.device
        rec = {}
        for i, blk in enumerate(self.model.layers):
            a = blk.attn
            rec[i] = torch.zeros(B, a.num_heads, a.head_k, a.head_v, device=dev, dtype=torch.float32)
        return GLACache(rec, torch.zeros(B, dtype=torch.long, device=dev))

    @torch.no_grad()
    def commit(self, cache, seqs):
        """Append token lists seqs[b] (each >= 1 token) to row b of `cache` (in
        place). Returns logits [B, V] at each row's last new token."""
        B = len(seqs)
        T = max(len(s) for s in seqs)
        dev = self.device
        tok = torch.zeros(B, T, dtype=torch.long, device=dev)
        for b, s in enumerate(seqs):
            tok[b, :len(s)] = torch.tensor(s, device=dev)
        nv = torch.tensor([len(s) for s in seqs], device=dev)
        vmask = torch.arange(T, device=dev)[None, :] < nv[:, None]
        L = len(self.model.layers)
        out = self(tok, states=[cache.rec[i] for i in range(L)], want_state=True, vmask=vmask,
                   return_logits=False)
        for i in range(L):
            cache.rec[i] = out["states"][i]
        cache.lens = cache.lens + nv
        return self.logits(out["hidden"][torch.arange(B, device=dev), nv - 1])

    def new_tree(self, B):
        return GLATreeBuf(B, self.device)

    def _tree_meta(self, cache, buf, parent):
        B, n = parent.shape
        Nb, N = buf.N, buf.N + n
        dev = parent.device
        ar = torch.arange(B, device=dev)
        anc = torch.zeros(B, N, N, dtype=torch.bool, device=dev)
        anc[:, :Nb, :Nb] = buf.anc
        pos = torch.cat([buf.pos, torch.zeros(B, n, dtype=torch.long, device=dev)], 1)
        for t in range(n):
            i = Nb + t
            p = parent[:, t]
            if (p >= i).any():
                raise ValueError("tree nodes must come after their parents")
            root = p < 0
            pc = p.clamp(min=0)
            row = anc[ar, pc] & ~root[:, None]
            row[:, i] = True
            anc[:, i] = row
            pos[:, i] = torch.where(root, cache.lens, pos[ar, pc] + 1)
        return anc, pos

    def _attn_tree(self, li, mod, x, cache, buf, anc, valid):
        B, n, _ = x.shape
        Nb = buf.N
        q, k, v, g = mod.qkvg(x)
        vm = valid[..., None, None]
        q = q.float() * mod.scale
        k = k.float() * vm
        v = v.float()
        g = g * vm
        old = buf.f.get(li)
        k_all = k if old is None else torch.cat([old["k"], k], 1)        # [B, N, H, K]
        v_all = v if old is None else torch.cat([old["v"], v], 1)
        g_all = g if old is None else torch.cat([old["g"], g], 1)
        buf.f[li] = {"k": k_all, "v": v_all, "g": g_all}
        G = torch.einsum("bij,bjhd->bihd", anc.float(), g_all)            # [B, N, H, K]
        Gn = G[:, Nb:]
        anc_n = anc[:, Nb:]                                               # [B, n, N]
        dec = (Gn[:, :, None] - G[:, None]).masked_fill(~anc_n[..., None, None], float("-inf")).exp()
        s = torch.einsum("bihd,bijhd,bjhd->bijh", q, dec, k_all)
        o = (torch.einsum("bihk,bhkv->bihv", q * Gn.exp(), cache.rec[li])
             + torch.einsum("bijh,bjhv->bihv", s, v_all))
        return mod.out(o, x)

    @torch.no_grad()
    def tree_step(self, cache, buf, tokens, parent, valid=None, meta=None):
        """Add n nodes per row (tokens, parent [B, n]; parent indexes an earlier
        node of `buf` or of this call, -1 = continues the committed sequence).
        Returns logits [B, n, V]. valid=False marks padding nodes (no-ops that
        must not be anyone's parent). meta = (anc [B, N, N], pos [B, N]) of the
        grown tree, precomputed for a fixed tree shape: skips _tree_meta's
        per-node loop and its host syncs (parent is then unused)."""
        B, n = tokens.shape
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=tokens.device)
        anc, pos = self._tree_meta(cache, buf, parent) if meta is None else meta
        h = self.model.embeddings(tokens)
        for i, blk in enumerate(self.model.layers):
            h = h + self._attn_tree(i, blk.attn, blk.attn_norm(h), cache, buf, anc, valid)
            h = h + blk.mlp(blk.mlp_norm(h))
        buf.anc, buf.pos, buf.N = anc, pos, anc.shape[1]
        return self.logits(self.model.norm(h))

    @torch.no_grad()
    def commit_tree(self, cache, buf, last):
        """Commit, per row, the root-to-`last` path of `buf` (last [B], -1 =
        nothing) by factor gather. In place on `cache`."""
        B = last.numel()
        dev = last.device
        ar = torch.arange(B, device=dev)
        has = last >= 0
        lc = last.clamp(min=0)
        onp = buf.anc[ar, lc] & has[:, None]                              # [B, N]
        for i, f in buf.f.items():
            G = torch.einsum("bij,bjhd->bihd", buf.anc.float(), f["g"])  # [B, N, H, K]
            Ga = G[ar, lc]                                                # [B, H, K]
            dec = (Ga[:, None] - G).masked_fill(~onp[..., None, None], float("-inf")).exp()
            S = Ga.exp()[..., None] * cache.rec[i] + torch.einsum("bjhk,bjhv->bhkv", dec * f["k"], f["v"])
            cache.rec[i] = torch.where(has[:, None, None, None], S, cache.rec[i])
        cache.lens = torch.where(has, buf.pos[ar, lc] + 1, cache.lens)

    @torch.no_grad()
    def full_logits(self, ids):
        """Reference: logits [1, T, V] of one plain forward from an empty state."""
        return self(ids).logits

    # ---------------- loading ----------------

    def save_pretrained(self, path):
        """config.json + model.safetensors (fla parameter names; a tied lm_head
        is left out and re-tied by from_pretrained)."""
        from safetensors.torch import save_file
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.config, f, indent=2)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.config.get("tie_word_embeddings", False):
            sd.pop("lm_head.weight", None)
        save_file(sd, os.path.join(path, "model.safetensors"))

    @classmethod
    def from_pretrained(cls, path, dtype=torch.bfloat16, device="cpu"):
        """An fla-hub GLA checkpoint, or a draft saved by main_small_lm.py
        (pytorch_model.bin with 'draft_model.' keys + config.json)."""
        path = resolve_path(path)
        cfg = read_config(path)
        with torch.device("meta"):
            model = cls(cfg)
        sd = load_weights(path)
        tie = cfg.get("tie_word_embeddings", False)
        if tie:
            sd.pop("lm_head.weight", None)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        if tie:
            missing = [m for m in missing if m != "lm_head.weight"]
            model.lm_head.weight = model.model.embeddings.weight
        if missing or unexpected:
            raise RuntimeError(f"{path}: missing={missing} unexpected={unexpected}")
        return model.to(device=device, dtype=dtype)


def resolve_path(path):
    """Local dir, or an HF repo id resolved through the local HF cache."""
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download
    return snapshot_download(path)


def read_config(path):
    if os.path.isdir(path):
        cfg_path = os.path.join(path, "config.json")
    else:   # repo id: fetch config.json only (never the whole repo)
        from huggingface_hub import hf_hub_download
        cfg_path = hf_hub_download(path, "config.json")
    with open(cfg_path) as f:
        return json.load(f)


def is_gla(path):
    """True if `path` (dir or HF repo id) holds a GLA checkpoint (model_type 'gla')."""
    try:
        return read_config(path).get("model_type") == "gla"
    except Exception:  # noqa: BLE001 - not resolvable or no config: not ours
        return False


def load_weights(path):
    sd = {}
    from safetensors.torch import load_file
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd.update(load_file(f))
    if not sd:
        for f in sorted(glob.glob(os.path.join(path, "pytorch_model*.bin"))):
            sd.update(torch.load(f, map_location="cpu", weights_only=True))
    if not sd:
        raise FileNotFoundError(f"no weights in {path}")
    pre = "draft_model."
    if any(k.startswith(pre) for k in sd):
        sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    return sd


# ---- state helpers (regen): a state is a list (one per layer) of [B, H, K, V] ----

def state_index(states, idx):
    return [s.index_select(0, idx) for s in states]


def state_cat(parts):
    return [torch.cat([p[i] for p in parts], 0) for i in range(len(parts[0]))]
