"""Train an EAGLE-style GDN draft for a GDN target (sdpo/gdn_eagle_model.py).

Modes (--mode): tf_kl (KL row, warm start), dpace, dpal, gto. One draft pass per
step, teacher forced. Conventions follow main_small_lm_tree_v2.py:
  DeepSpeed config scheduler (WarmupDecayLR, 10% warmup, --lr = peak),
  <savedir>/state_N (DeepSpeed, frozen target excluded) + hf_epoch_N (draft only),
  mid-epoch checkpoints in <savedir>/mid with progress.json (resume skips the
  finished micro-batches), train_steps.jsonl and epoch_metrics.jsonl,
  EVAL_SBATCH=<slurm> queues one accept-length eval per epoch
  (sbatch --export=ALL,CKPT=<hf_epoch_N>,NAME=<tag>_e<N>).

  deepspeed sdpo/main_gdn_eagle.py --deepspeed_config sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json \
      --basepath $TARGET --draftpath scratch --trainpath train.jsonl --testpath val80.jsonl \
      --savedir $RUN --mode tf_kl --lr 1e-4 --num_epochs 2

A GLA target (config model_type "gla") trains the GLA pair instead
(sdpo/gla_pair_model.GlaPairModel: standalone GLA draft LM from --draftpath, same
modes and losses; hf_epoch_N holds the draft's config.json + model.safetensors).

A Qwen3.5 target (config model_type "qwen3_5*") trains the Qwen3.5 pair
(sdpo/qwen35_pair_model.Qwen35PairModel: standalone Qwen3.5 draft LM from --draftpath, same
modes and losses). Its data goes through the chat template with thinking on, the
same tokenization and loss mask as lls's main_small_lm.py (sdpo/data_pipeline.build_dataset);
hf_epoch_N is the draft's HF save_pretrained dir (load with qwen35_pair.load_qwen35).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys

import deepspeed
import torch
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_gdn import DataCollator, build_dataset_gdn  # noqa: E402
from gdn_eagle_model import GdnEagleModel  # noqa: E402
from gdn_lm import resolve_path  # noqa: E402
from gla_lm import is_gla  # noqa: E402
from qwen35_pair_model import is_qwen35  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--basepath", required=True)
p.add_argument("--draftpath", default="scratch", help="draft dir, or 'scratch' for random init")
p.add_argument("--trainpath", required=True)
p.add_argument("--testpath", required=True)
p.add_argument("--savedir", required=True)
p.add_argument("--mode", choices=["tf_kl", "dpace", "dpal", "gto"], default="tf_kl")
p.add_argument("--aux_layers", default="", help="e.g. 2,12,22 (scratch draft only)")
p.add_argument("--gamma", type=int, default=7)
p.add_argument("--top_k_per_depth", default="4,3,2,1,1,1,1", help="GTO tree")
p.add_argument("--path_topk", type=int, default=4, help="GTO reward paths (0 = all, the full tree)")
p.add_argument("--dpace_alpha", type=float, default=0.5)
p.add_argument("--dpal_rho", type=float, default=0.3)
p.add_argument("--dpal_local", choices=["kl", "la", "ce", "renyi"], default="kl")
p.add_argument("--loss_temperature", type=float, default=1.0, help="D-PAL p/q temperature")
p.add_argument("--gto_coef", type=float, default=1.0)
p.add_argument("--gto_ref", default="", help="GTO reference draft (default: --draftpath)")
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--max_train_samples", type=int, default=None)
p.add_argument("--num_epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--warmup_rule", choices=["tenth", "qwen", "large_four"], default="tenth",
               help="tenth: warmup = 10%% of the steps. large_four: the Qwen3-0.6B+8B large run "
                    "(upstream/5test sdpo/scripts/tree_eal/run_large_four.sh; its ds_train.json has warmup 20, "
                    "total 15842): warmup = min(20, max(2, steps // 10)), total = steps + 5. "
                    "qwen (superseded): run_newmix_kl_chain_tree.sh, warmup = min(200, max(50, steps // 20)), "
                    "total = steps + 10")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--save_every_steps", type=int, default=1000)
p.add_argument("--local_rank", type=int, default=-1)
p = deepspeed.add_config_arguments(p)
args = p.parse_args()

with open(args.deepspeed_config) as f:
    ds_config = json.load(f)
torch.manual_seed(args.seed)

base = resolve_path(args.basepath)
tokenizer = AutoTokenizer.from_pretrained(base)
QWEN35 = is_qwen35(base)
if QWEN35:
    # lls's main_small_lm.py tokenization (chat template, thinking on, rows over max_len
    # dropped unless --max_train_samples, shuffle seed 42)
    from data_pipeline import build_dataset as build_dataset_chat
    train_ds = build_dataset_chat(tokenizer, args.trainpath, args.max_len,
                                  max_samples=args.max_train_samples, gamma=args.gamma)
    test_ds = build_dataset_chat(tokenizer, args.testpath, args.max_len, gamma=args.gamma)
else:
    train_ds = build_dataset_gdn(tokenizer, args.trainpath, args.max_len,
                                 max_samples=args.max_train_samples, gamma=args.gamma)
    test_ds = build_dataset_gdn(tokenizer, args.testpath, args.max_len, gamma=args.gamma)

n_gpus = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
micro_bs = ds_config["train_micro_batch_size_per_gpu"]
grad_accum = ds_config["gradient_accumulation_steps"]
effective_bs = micro_bs * grad_accum * n_gpus
steps_per_epoch = math.ceil(len(train_ds) / effective_bs)
total_steps = steps_per_epoch * args.num_epochs
if args.warmup_rule == "large_four":
    ds_config["scheduler"]["params"]["total_num_steps"] = total_steps + 5
    ds_config["scheduler"]["params"]["warmup_num_steps"] = min(20, max(2, total_steps // 10))
elif args.warmup_rule == "qwen":
    ds_config["scheduler"]["params"]["total_num_steps"] = total_steps + 10
    ds_config["scheduler"]["params"]["warmup_num_steps"] = min(200, max(50, total_steps // 20))
else:
    ds_config["scheduler"]["params"]["total_num_steps"] = max(1, total_steps)
    ds_config["scheduler"]["params"]["warmup_num_steps"] = max(1, total_steps // 10)
if args.lr is not None:
    ds_config["scheduler"]["params"]["warmup_max_lr"] = args.lr
iters_per_epoch = math.ceil(math.ceil(len(train_ds) / n_gpus) / micro_bs)
save_every = math.ceil(args.save_every_steps / grad_accum) * grad_accum if args.save_every_steps > 0 else 0
print(f"[GDN-EAGLE] mode={args.mode} train={len(train_ds)} test={len(test_ds)} gpus={n_gpus} "
      f"micro_bs={micro_bs} eff_bs={effective_bs} steps/epoch={steps_per_epoch} "
      f"lr={ds_config['scheduler']['params']['warmup_max_lr']} "
      f"warmup={ds_config['scheduler']['params']['warmup_num_steps']}/"
      f"{ds_config['scheduler']['params']['total_num_steps']}", flush=True)

dtype = torch.bfloat16 if ds_config.get("bf16", {}).get("enabled") else torch.float16
top_k = [int(x) for x in args.top_k_per_depth.split(",") if x.strip()]
if QWEN35:
    from qwen35_pair_model import Qwen35PairModel
    model = Qwen35PairModel(base, resolve_path(args.draftpath), dtype=dtype, gamma=args.gamma,
                            top_k_per_depth=top_k)
elif is_gla(base):
    from gla_pair_model import GlaPairModel
    model = GlaPairModel(base, resolve_path(args.draftpath), dtype=dtype, gamma=args.gamma,
                         top_k_per_depth=top_k)
else:
    model = GdnEagleModel(base, args.draftpath,
                          aux_layers=[int(x) for x in args.aux_layers.split(",") if x.strip()] or None,
                          dtype=dtype, gamma=args.gamma, top_k_per_depth=top_k)
if args.mode == "gto":
    ref = args.gto_ref or args.draftpath
    model.init_ref_draft(resolve_path(ref) if (QWEN35 or is_gla(base)) else ref, dtype)
print(f"[GDN-EAGLE] aux_layers={model.aux_layers} draft params="
      f"{sum(q.numel() for q in model.draft_model.parameters()) / 1e6:.1f}M", flush=True)
trainable = [q for q in model.draft_model.parameters() if q.requires_grad]
args.deepspeed_config = None  # config is passed (edited) below; DeepSpeed refuses both
engine, _, _, _ = deepspeed.initialize(args=args, model=model, model_parameters=trainable,
                                       config=ds_config)
model.target_model.restore_fp32_gates()
rank = deepspeed.comm.get_rank()
world = deepspeed.comm.get_world_size()
dev = torch.device("cuda", deepspeed.comm.get_local_rank())

fwd_kw = dict(mode=args.mode, gamma=args.gamma, dpace_alpha=args.dpace_alpha,
              dpal_rho=args.dpal_rho, dpal_local=args.dpal_local,
              loss_temperature=args.loss_temperature, gto_coef=args.gto_coef,
              path_topk=args.path_topk)


class SkipSampler(torch.utils.data.Sampler):
    def __init__(self, base_sampler, bs):
        self.base, self.bs, self.skip = base_sampler, bs, 0

    def set_epoch(self, e):
        self.base.set_epoch(e)

    def __iter__(self):
        return iter(list(self.base)[self.skip * self.bs:])

    def __len__(self):
        return max(len(self.base) - self.skip * self.bs, 0)


sampler = SkipSampler(DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                         seed=args.seed), micro_bs)
train_loader = DataLoader(train_ds, batch_size=micro_bs, sampler=sampler, num_workers=2,
                          collate_fn=DataCollator(), pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=micro_bs, collate_fn=DataCollator(),
                         sampler=DistributedSampler(test_ds, num_replicas=world, rank=rank,
                                                    shuffle=False))

os.makedirs(args.savedir, exist_ok=True)
mid_dir = os.path.join(args.savedir, "mid")
mid_meta = os.path.join(mid_dir, "progress.json")
step_log = os.path.join(args.savedir, "train_steps.jsonl")
epoch_log = os.path.join(args.savedir, "epoch_metrics.jsonl")


def latest_state(d):
    best = -1
    for sub in os.listdir(d):
        m = re.match(r"state_(\d+)$", sub)
        if m and os.path.isfile(os.path.join(d, sub, "latest")):
            best = max(best, int(m.group(1)))
    return best


start_epoch, skip, global_step, sums = latest_state(args.savedir) + 1, 0, 0, None
if start_epoch > 0:
    engine.load_checkpoint(os.path.join(args.savedir, f"state_{start_epoch - 1}"),
                           load_module_strict=False)
    global_step = start_epoch * iters_per_epoch
if os.path.isfile(mid_meta):
    with open(mid_meta) as f:
        mp = json.load(f)
    if mp["epoch"] >= start_epoch:
        print(f"[GDN-EAGLE] resuming mid-epoch {mid_dir}/{mp['tag']}", flush=True)
        engine.load_checkpoint(mid_dir, tag=mp["tag"], load_module_strict=False)
        start_epoch, skip, global_step, sums = mp["epoch"], mp["batches_done"], mp["global_step"], mp["sums"]
model.target_model.restore_fp32_gates()
if rank == 0 and os.path.isfile(step_log):
    with open(step_log) as f:
        kept = [l for l in f if l.strip() and json.loads(l).get("step", 0) <= global_step]
    with open(step_log, "w") as f:
        f.writelines(kept)


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def save_mid(epoch, done, sums_now):
    tag = f"e{epoch}_b{done}"
    engine.save_checkpoint(mid_dir, tag=tag, exclude_frozen_parameters=True)
    deepspeed.comm.barrier()
    if rank == 0:
        prev = None
        if os.path.isfile(mid_meta):
            with open(mid_meta) as f:
                prev = json.load(f).get("tag")
        with open(mid_meta, "w") as f:
            json.dump({"epoch": epoch, "batches_done": done, "global_step": global_step,
                       "tag": tag, "sums": sums_now}, f)
        if prev and prev != tag:
            subprocess.run(["rm", "-rf", os.path.join(mid_dir, prev)], check=False)


@torch.no_grad()
def evaluate():
    model.eval()
    tot = {"kl": 0.0, "top1": 0.0, "tau": 0.0, "loss": 0.0, "n": 0}
    for data in test_loader:
        _, _, m = engine(input_ids=data["input_ids"].to(dev),
                         attention_mask=data["attention_mask"].to(dev),
                         loss_mask=data["loss_mask"].to(dev), **fwd_kw)
        if m["num_anchors"] == 0:
            continue
        tot["kl"] += m["kl_loss"]
        tot["top1"] += m["top1_acc"]
        tot["tau"] += m["eal_mean"]
        tot["loss"] += m["total_loss"]
        tot["n"] += 1
    t = torch.tensor([tot[k] for k in ("kl", "top1", "tau", "loss", "n")], device=dev)
    deepspeed.comm.all_reduce(t)
    n = max(t[4].item(), 1.0)
    model.train()
    return {"test_kl": t[0].item() / n, "test_top1": t[1].item() / n,
            "test_tf_chain_al": t[2].item() / n, "test_loss": t[3].item() / n}


for epoch in range(start_epoch, args.num_epochs):
    sampler.set_epoch(epoch + 1)
    sampler.skip = skip
    model.train()
    s = sums or {"loss": 0.0, "kl": 0.0, "tau": 0.0, "n": 0}
    sums = None
    for bi, data in enumerate(tqdm(train_loader, desc=f"epoch {epoch}", initial=skip,
                                   total=iters_per_epoch, disable=rank != 0), start=skip):
        if save_every and bi > skip and bi % save_every == 0:
            save_mid(epoch, bi, s)
            if rank == 0:
                model.draft_model.save_pretrained(os.path.join(args.savedir, "hf_mid"))
        loss, _, m = engine(input_ids=data["input_ids"].to(dev),
                            attention_mask=data["attention_mask"].to(dev),
                            loss_mask=data["loss_mask"].to(dev), **fwd_kw)
        engine.backward(loss)
        gn = engine.get_global_grad_norm()
        engine.step()
        global_step += 1
        if m["num_anchors"] == 0:
            continue
        s["loss"] += m["total_loss"]
        s["kl"] += m["kl_loss"]
        s["tau"] += m["eal_mean"]
        s["n"] += 1
        if rank == 0:
            row = {"step": global_step, "epoch": epoch, "loss": m["total_loss"], "kl": m["kl_loss"],
                   "top1": m["top1_acc"], "tf_chain_al": m["eal_mean"],
                   "grad_norm": float("nan") if gn is None else float(gn),
                   "lr": engine.get_lr()[0], "num_anchors": m["num_anchors"]}
            for k in ("dpal_alpha", "gto_loss", "gto_reward"):
                if k in m:
                    row[k] = m[k]
            append(step_log, row)
            if global_step % 20 == 0:
                print(f"  step {global_step} ep {epoch} | " + "  ".join(
                    f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float)), flush=True)
    skip = 0
    engine.save_checkpoint(os.path.join(args.savedir, f"state_{epoch}"),
                           exclude_frozen_parameters=True)
    hf_dir = os.path.join(args.savedir, f"hf_epoch_{epoch}")
    if rank == 0:
        model.draft_model.save_pretrained(hf_dir)
    ev = evaluate()
    if rank == 0:
        n = max(s["n"], 1)
        row = {"epoch": epoch, "step": global_step, "train_loss": s["loss"] / n,
               "train_kl": s["kl"] / n, "train_tf_chain_al": s["tau"] / n, **ev, "hf_dir": hf_dir}
        sb = os.environ.get("EVAL_SBATCH", "")
        if sb:
            name = f"{os.path.basename(os.path.normpath(args.savedir))}_e{epoch}"
            r = subprocess.run(["sbatch", "--parsable", f"--export=ALL,CKPT={hf_dir},NAME={name}", sb],
                               capture_output=True, text=True)
            row["accept_length_eval_job"] = r.stdout.strip() or r.stderr.strip()
        append(epoch_log, row)
        print(f"[GDN-EAGLE] epoch {epoch}: {row}", flush=True)
    deepspeed.comm.barrier()
print("[GDN-EAGLE] done", flush=True)
