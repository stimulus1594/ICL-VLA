"""SFT of Qwen3-VL-8B-Instruct on a training query file (vlm_critic/GOAL.md 5.4): answer mode, loss on the answer only.

  torchrun --nproc_per_node 8 scripts/sft.py --name sft_demo --data data/train_queries/sft_demo.jsonl

Defaults (GOAL.md 5.4): LoRA r 64 on every linear layer of the language model (q k v o gate up down; the vision tower and
its merger frozen, lm_head not adapted), lora_alpha 128, dropout 0.05; learning rate 1e-4, cosine, warmup 3%, global
batch 64 (8 GPUs x 8), bf16, one epoch, the last checkpoint is the model. The training file is read in order: each
global batch is one stratified block of vcb.trainq (sequential sampler; accelerate gives process i the micro-batches
i, i + 8, ... so a global step consumes 64 consecutive queries). --full trains every language-model weight instead
(FSDP; only if M1 decides so).

Writes outputs/checkpoints/<name>/ (adapter or weights, trainer state, log_history.jsonl, run.json).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

import torch


def git_rev(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


LM_TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--per_device", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N queries only (smoke tests)")
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()

    from vcb import guard
    from vcb import paths as P

    guard.install("train")
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import SequentialSampler
    from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    from vcb import sft_data
    from vcb import trainq as TQ

    base = args.base or P.BASE_MODEL
    out = args.out or f"{P.CHECKPOINTS}/{args.name}"
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rows = TQ.load(args.data)
    if args.limit:
        rows = rows[:args.limit]
    bad = [r["qid"] for r in rows if r["role"] != "train" or r.get("held") is not None]
    if bad:
        raise SystemExit(f"non-train queries in {args.data}: {bad[:5]}")
    gb = args.per_device * world * args.grad_accum
    if TQ.BLOCK_SFT % gb and gb % TQ.BLOCK_SFT:
        print(f"warning: global batch {gb} is not aligned with the {TQ.BLOCK_SFT}-query blocks", flush=True)
    ds = Dataset.from_dict({"q": [json.dumps(r) for r in rows]})

    processor = AutoProcessor.from_pretrained(base)
    # full fine-tuning keeps fp32 master weights (FSDP computes in bf16); LoRA trains on the bf16 base
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32 if args.full else torch.bfloat16,
                                                        attn_implementation="sdpa")
    for n, p in model.named_parameters():
        p.requires_grad_(False)
    if args.full:  # the language model (embeddings, decoder layers, final norm, lm_head); vision tower and merger frozen
        for n, p in model.named_parameters():
            if n.startswith("model.language_model.") or n.startswith("lm_head."):
                p.requires_grad_(True)
    else:
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=LM_TARGETS, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"trainable {n_train / 1e6:.1f}M of {n_all / 1e9:.2f}B parameters", flush=True)
        if not args.full:
            vis = [n for n, p in model.named_parameters() if p.requires_grad and ".visual." in n]
            assert not vis, vis[:3]

    cfg = SFTConfig(
        output_dir=out, per_device_train_batch_size=args.per_device, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True, logging_steps=5, save_strategy="no",
        report_to=["tensorboard"], logging_dir=f"{out}/tb", gradient_checkpointing=not args.full,
        gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True}, dataloader_num_workers=args.workers,
        dataloader_persistent_workers=args.workers > 0, dataloader_prefetch_factor=4 if args.workers > 0 else None,
        ddp_find_unused_parameters=False, seed=0, data_seed=0, max_length=None, completion_only_loss=None,
        save_only_model=True, weight_decay=0.0, max_grad_norm=1.0,
        fsdp="full_shard auto_wrap" if args.full else "",
        fsdp_config={"transformer_layer_cls_to_wrap": ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"],
                     "use_orig_params": True, "activation_checkpointing": True,
                     "state_dict_type": "FULL_STATE_DICT"} if args.full else None,
    )

    class Seq(SFTTrainer):
        def _get_train_sampler(self, train_dataset=None):  # read the stratified blocks in order
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    log_path = f"{out}/log_history.jsonl"

    class LogCB(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if state.is_world_process_zero and logs:
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": state.global_step, "time": time.time(), **logs}) + "\n")

    trainer = Seq(model=model, args=cfg, train_dataset=ds, data_collator=sft_data.Collator(processor),
                  processing_class=processor, callbacks=[LogCB()])
    t0 = time.time()
    if rank == 0:
        os.makedirs(out, exist_ok=True)
    res = trainer.train()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_all = [torch.tensor(peak, device="cuda")]
    if torch.distributed.is_initialized():
        g = [torch.zeros(1, device="cuda") for _ in range(world)]
        torch.distributed.all_gather(g, peak_all[0].reshape(1))
        peak_all = [float(x) for x in g]
    else:
        peak_all = [peak]
    if not args.no_save:
        trainer.save_model(f"{out}/final")
        if rank == 0:
            processor.save_pretrained(f"{out}/final")
    if rank == 0:
        info = {"name": args.name, "data": os.path.abspath(args.data), "queries": len(rows), "base": base,
                "args": vars(args), "global_batch": gb, "steps": trainer.state.global_step, "seconds": round(dt, 1),
                "seconds_per_step": round(dt / max(1, trainer.state.global_step), 2),
                "train_loss": res.training_loss, "peak_mem_gib_per_gpu": [round(x, 1) for x in peak_all],
                "trainable_params": n_train, "host": socket.gethostname(),
                "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "vcb_version": git_rev(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "vc_version": git_rev(P.VC_CODE), "torch": torch.__version__, "python": sys.version.split()[0]}
        with open(f"{out}/run.json", "w") as f:
            json.dump(info, f, indent=1)
        print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
