"""GPU checks for the GLA pair on the real checkpoints (run in a held GPU):
    source sdpo/slurm/gla_common.sh && python sdpo/scripts/gla/gpu_check.py

  T  draft and target tokenizers are identical
  A  GLALM fla backend (chunk_gla) == naive recurrence (340M, fp32)
  B  GLALM == fla's own GLAForCausalLM (340M, fp32), or, if fla's HF model does
     not load with this transformers, layer 0 == fla.layers.GatedLinearAttention
  C  next-token loss on regen-style text is sane for both models (bf16)
  D  2.7B bf16: SpecLA tree_step / commit_tree == plain forward (argmax + rel err)
  G  draft forward + backward in bf16 through chunk_gla: finite loss and grads
"""

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from gla_lm import GLALM, load_weights, read_config, resolve_path  # noqa: E402

DRAFT = os.environ.get("DRAFT0", "fla-hub/gla-340M-15B")
BASE = os.environ.get("BASE", "fla-hub/gla-2.7B-100B")
FAILS = []
TEXT = ("User: Explain why the sky is blue in two short paragraphs.\nAssistant: The sky looks blue "
        "because sunlight is scattered by the molecules of the air. Light with short wavelengths, "
        "such as blue and violet, is scattered much more strongly than red light, a process known "
        "as Rayleigh scattering. When we look at any part of the sky away from the sun, we see this "
        "scattered light, which is mostly blue.\n\nWe do not see a violet sky because the sun emits "
        "less violet light, part of it is absorbed high in the atmosphere, and our eyes are more "
        "sensitive to blue. At sunrise and sunset the light travels through more air, so most of the "
        "blue is scattered away and the sky near the horizon turns red and orange.")


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def main():
    dev = "cuda"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_path(BASE))
    tok_d = AutoTokenizer.from_pretrained(resolve_path(DRAFT))
    ids = tok(TEXT, return_tensors="pt").input_ids.to(dev)
    same = tok_d(TEXT).input_ids == ids[0].tolist() and len(tok) == len(tok_d)
    check("T tokenizers identical", same, f"(vocab {len(tok)}, {ids.shape[1]} tokens)")

    m32 = GLALM.from_pretrained(DRAFT, torch.float32, dev).eval()
    with torch.no_grad():
        z_fla = m32(ids).logits
        os.environ["GLA_BACKEND"] = "naive"
        z_nv = m32(ids).logits
        os.environ["GLA_BACKEND"] = "auto"
    check("A fla chunk_gla == naive (fp32)", rel(z_fla, z_nv) < 2e-3, f"(rel {rel(z_fla, z_nv):.2e})")

    try:
        from fla.models import GLAForCausalLM
        ref = GLAForCausalLM.from_pretrained(resolve_path(DRAFT), torch_dtype=torch.float32).to(dev).eval()
        with torch.no_grad():
            z_ref = ref(ids).logits.float()
        check("B GLALM == fla GLAForCausalLM (fp32)", rel(z_fla, z_ref) < 5e-3,
              f"(rel {rel(z_fla, z_ref):.2e}, argmax agree "
              f"{(z_fla.argmax(-1) == z_ref.argmax(-1)).float().mean().item():.3f})")
        del ref
    except Exception as e:  # noqa: BLE001
        print(f"[INFO] fla HF model unavailable ({type(e).__name__}: {str(e)[:300]}); layer test instead")
        from fla.layers import GatedLinearAttention
        cfg = read_config(resolve_path(DRAFT))
        lay = GatedLinearAttention(mode="chunk", hidden_size=cfg["hidden_size"], expand_k=cfg["expand_k"],
                                   expand_v=cfg["expand_v"], num_heads=cfg["num_heads"],
                                   use_short_conv=False, use_output_gate=True, gate_fn="swish",
                                   norm_eps=cfg["norm_eps"], fuse_norm=cfg.get("fuse_norm", True),
                                   layer_idx=0).to(dev).float()
        sd = {k[len("model.layers.0.attn."):]: v for k, v in load_weights(resolve_path(DRAFT)).items()
              if k.startswith("model.layers.0.attn.")}
        print("  fla layer load:", lay.load_state_dict(sd, strict=True))
        x = torch.randn(1, 200, cfg["hidden_size"], device=dev) * 0.5
        with torch.no_grad():
            o_ref = lay(x)[0]
            o_me = m32.model.layers[0].attn(x)[0]
        check("B layer 0 == fla GatedLinearAttention (fp32, T=200)", rel(o_me, o_ref) < 5e-3,
              f"(rel {rel(o_me, o_ref):.2e})")
    del m32

    drf = GLALM.from_pretrained(DRAFT, torch.bfloat16, dev).eval()
    tgt = GLALM.from_pretrained(BASE, torch.bfloat16, dev).eval()
    with torch.no_grad():
        for name, m in (("340M", drf), ("2.7B", tgt)):
            lg = m(ids).logits.float()
            nll = F.cross_entropy(lg[0, :-1], ids[0, 1:]).item()
            check(f"C {name} next-token loss sane", nll < 3.5, f"(nll {nll:.3f} nats/token)")
        zt = tgt(ids).logits.float()[0]
        zd = drf(ids).logits.float()[0]
        print(f"  [info] draft/target top-1 agreement on TEXT: "
              f"{(zt.argmax(-1) == zd.argmax(-1)).float().mean().item():.3f}")

    # D: tree verify on the real target (bf16)
    P = 40
    seq = ids[0].tolist()
    cache = tgt.new_cache(1)
    tgt.commit(cache, [seq[:P]])
    parent = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 6]
    toks = torch.tensor([[seq[P], seq[P + 1], 1234, seq[P + 2], 555, 42, seq[P + 3], 777, 99, seq[P + 4]]],
                        device=dev)
    buf = tgt.new_tree(1)
    with torch.no_grad():
        lt = torch.cat([tgt.tree_step(cache, buf, toks[:, :4], torch.tensor([parent[:4]], device=dev)),
                        tgt.tree_step(cache, buf, toks[:, 4:], torch.tensor([parent[4:]], device=dev))], 1)
    worst, agree = 0.0, 0
    for i in range(len(parent)):
        path, j = [], i
        while j >= 0:
            path.append(int(toks[0, j]))
            j = parent[j]
        full = tgt.full_logits(torch.tensor([seq[:P] + path[::-1]], device=dev))[0, -1]
        worst = max(worst, rel(lt[0, i], full))
        agree += int(lt[0, i].argmax() == full.argmax())
    check("D1 2.7B tree_step == plain forward (bf16)", worst < 3e-2 and agree >= len(parent) - 1,
          f"(worst rel {worst:.2e}, argmax agree {agree}/{len(parent)})")
    tgt.commit_tree(cache, buf, torch.tensor([9], device=dev))     # path 0-1-3-6-9 = seq[P:P+5]
    z = tgt.commit(cache, [seq[P + 5:P + 8]])
    full = tgt.full_logits(torch.tensor([seq[:P + 8]], device=dev))[0, -1]
    check("D2 2.7B commit_tree + commit == plain forward (bf16)",
          rel(z[0], full) < 3e-2 and int(z[0].argmax()) == int(full.argmax()),
          f"(rel {rel(z[0], full):.2e})")

    # G: draft training step in bf16 (chunk_gla backward), KL to the target
    drf.train()
    batch = ids.repeat(2, 1)
    with torch.no_grad():
        tp = F.softmax(tgt(batch).logits.float(), -1)
    lp = F.log_softmax(drf(batch).logits.float(), -1)
    loss = F.kl_div(lp, tp, reduction="batchmean") / batch.shape[1]
    loss.backward()
    gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in drf.parameters() if p.grad is not None)).item()
    ok = torch.isfinite(loss).item() and gn == gn and gn > 0
    check("G draft bf16 forward + backward (chunk_gla) finite", ok,
          f"(KL {loss.item():.4f}, grad norm {gn:.3f}, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
