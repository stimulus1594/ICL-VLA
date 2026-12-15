"""GRPO with verifiable rewards (vlm_critic/GOAL.md 5.4): reasoning-mode prompts of vc.prompts, reward 1 for the correct
yes / no (the simulator's done label or the subtask label of the query) plus 0.1 for the format.

  torchrun --nproc_per_node 8 scripts/grpo.py --name rl_base --data data/train_queries/grpo_s.jsonl [--base models/sft_s]

Settings (GOAL.md 5.4 where it fixes them): 8 completions per prompt, temperature 1.0, completions up to 384 tokens, 32
prompts per step (8 GPUs x 8 completions per micro-batch x 4 accumulation steps = one generation batch = one 32-prompt
block of vcb.trainq, read in order), 400 steps, a checkpoint every 50 steps; LoRA r 64 on every linear layer of the
language model, vision tower frozen (as the SFT models). TRL 1.13 has no dynamic sampling (DAPO): groups whose 8 rewards
are equal give no gradient and are only counted (frac_reward_zero_std). Choices not fixed by the task: learning rate 1e-5
(constant after a 3% warmup, so a run can be continued to 800 steps), beta 0.001 (so the KL to the starting model is
measured and logged), TRL defaults otherwise (loss_type dapo, epsilon 0.2, group reward scaling, vLLM importance
sampling correction). Generation: vLLM colocated with the trainer (TRL vllm_mode colocate).

Rewards
  accuracy  1.0 if the first word after the first <answer> is yes / no (any case) and equals the label, else 0.0 (the
            readout reads the same position)
  format    0.1 if the completion is <think>...</think> then <answer>yes|no</answer> and nothing else (whitespace allowed)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time

import torch

ANSWER_RE = re.compile(r"<answer>\s*([A-Za-z]+)", re.S)
FORMAT_RE = re.compile(r"^\s*<think>(?:(?!<think>|</think>).)*</think>\s*<answer>\s*(yes|no)\s*</answer>\s*$", re.S | re.I)
LM_TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def completion_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):  # conversational: [{"role": "assistant", "content": ...}]
        m = c[-1]["content"] if c else ""
        if isinstance(m, list):
            return "".join(x.get("text", "") for x in m if isinstance(x, dict))
        return m
    return str(c)


def parse_answer(text: str) -> str | None:
    m = ANSWER_RE.search(text)
    if not m:
        return None
    w = m.group(1).lower()
    return w if w in ("yes", "no") else None


COMPLETION_LOG: dict = {"path": None, "calls": 0, "every": 10}


def accuracy_reward(prompts, completions, label, **kw) -> list[float]:
    out = []
    for c, y in zip(completions, label):
        a = parse_answer(completion_text(c))
        out.append(1.0 if a is not None and (a == "yes") == bool(int(y)) else 0.0)
    # rank 0 keeps the completions of one prompt group every `every` generation batches (for the report)
    if COMPLETION_LOG["path"] and os.environ.get("RANK", "0") == "0":
        if COMPLETION_LOG["calls"] % COMPLETION_LOG["every"] == 0:
            qs = kw.get("q") or [None] * len(out)
            with open(COMPLETION_LOG["path"], "a") as f:
                for c, y, r, qj in list(zip(completions, label, out, qs))[:8]:
                    q = json.loads(qj) if isinstance(qj, str) else {}
                    f.write(json.dumps({"call": COMPLETION_LOG["calls"], "qid": q.get("qid"), "type": q.get("type"),
                                        "cell": q.get("cell"), "label": int(y), "reward": r,
                                        "text": completion_text(c)}) + "\n")
        COMPLETION_LOG["calls"] += 1
    return out


def format_reward(prompts, completions, **kw) -> list[float]:
    return [0.1 if FORMAT_RE.match(completion_text(c)) else 0.0 for c in completions]


def git_rev(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default=None, help="starting model (default Qwen3-VL-8B-Instruct; rl_sft: merged sft_s)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.001)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--per_device", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_completion", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--vllm_mem", type=float, default=0.3)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from (continue to --max_steps)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()

    from vcb import guard
    from vcb import paths as P

    guard.install("train")
    import trl.generation.vllm_generation as TVG
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from vc import prompts as PR
    from vcb import chat
    from vcb import trainq as TQ

    _LLM = TVG.LLM
    image_pad: list[int] = []  # set once the processor is loaded

    def LLM(*a, **kw):
        # the prompts hold at most 9 images of 256 x 256: size vLLM's profiling and limits for that
        kw.setdefault("limit_mm_per_prompt", {"image": {"count": 9, "width": 256, "height": 256}})
        llm = _LLM(*a, **kw)
        gen = llm.generate

        def generate(prompts, *ga, **gk):
            # TRL 1.13 passes prompt_token_ids whose image placeholders are already expanded (64 <|image_pad|> per
            # image); vLLM 0.19.1 expands every placeholder again, so the model would see corrupted prompts
            # (scripts/diag_logprob.py: mean |logp_vllm - logp_hf| 0.45 per token instead of 0.02-0.03). One
            # <|image_pad|> per image is vLLM's input format; it returns the expanded ids, which TRL trains on.
            pad = image_pad[0]
            fixed = []
            for p in prompts:
                if isinstance(p, dict) and "prompt_token_ids" in p and "multi_modal_data" in p:
                    ids = list(p["prompt_token_ids"])
                    ids = [t for i, t in enumerate(ids) if not (t == pad and i > 0 and ids[i - 1] == pad)]
                    p = {**p, "prompt_token_ids": ids}
                fixed.append(p)
            return gen(fixed, *ga, **gk)

        llm.generate = generate
        return llm

    TVG.LLM = LLM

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
    prompts_per_step = args.per_device * world * args.grad_accum // args.num_generations
    if prompts_per_step != TQ.BLOCK_GRPO and rank == 0:
        print(f"warning: {prompts_per_step} prompts per step, blocks of {TQ.BLOCK_GRPO}", flush=True)
    need = prompts_per_step * args.max_steps
    if len(rows) < need:
        raise SystemExit(f"{len(rows)} prompts < {need} needed for {args.max_steps} steps")
    ds = Dataset.from_dict({"q": [json.dumps(r) for r in rows], "label": [int(r["label"]) for r in rows]})

    def to_prompt(batch):
        prompts = []
        for s in batch["q"]:
            q = json.loads(s)
            parts = PR.prompt(q, "reason")
            prompts.append(chat.messages(parts, chat.load_images(parts)))
        return {"prompt": prompts, "label": batch["label"], "q": batch["q"]}

    ds = ds.with_transform(to_prompt)

    # left padding as TRL's own default processor: TRL left-pads prompt_ids itself, but the processor call that builds
    # mm_token_type_ids for the forward pass uses the processor's padding side (right by default -> misaligned M-RoPE)
    processor = AutoProcessor.from_pretrained(base, padding_side="left", truncation_side="left")
    image_pad.append(processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=LM_TARGETS, bias="none", task_type="CAUSAL_LM")
    cfg = GRPOConfig(
        output_dir=out, learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_ratio=0.03,
        per_device_train_batch_size=args.per_device, gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations, max_completion_length=args.max_completion,
        temperature=args.temperature, max_steps=args.max_steps, beta=args.beta, bf16=True, logging_steps=1,
        save_strategy="no" if args.no_save else "steps", save_steps=args.save_steps, save_only_model=False,
        report_to=["tensorboard"], logging_dir=f"{out}/tb", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=True, vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem, vllm_max_model_length=2048, shuffle_dataset=False,
        remove_unused_columns=False, dataloader_num_workers=0, seed=0, ddp_find_unused_parameters=False,
        log_completions=True, num_completions_to_print=0, log_multimodal=False, reward_weights=[1.0, 1.0],
        max_grad_norm=1.0, weight_decay=0.0,
    )
    log_path = f"{out}/log_history.jsonl"
    COMPLETION_LOG["path"] = f"{out}/completions_sample.jsonl"

    class LogCB(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if state.is_world_process_zero and logs:
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": state.global_step, "time": time.time(), **logs}) + "\n")

    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy_reward, format_reward], args=cfg, train_dataset=ds,
                          processing_class=processor, peft_config=lcfg, callbacks=[LogCB()])
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        trainer.model.print_trainable_parameters()
    t0 = time.time()
    res = trainer.train(resume_from_checkpoint=args.resume)
    dt = time.time() - t0
    peak = torch.tensor([torch.cuda.max_memory_allocated() / 2 ** 30], device="cuda")
    if torch.distributed.is_initialized():
        g = [torch.zeros(1, device="cuda") for _ in range(world)]
        torch.distributed.all_gather(g, peak)
        peaks = [round(float(x), 1) for x in g]
    else:
        peaks = [round(float(peak), 1)]
    if not args.no_save:
        trainer.save_model(f"{out}/final")
    if rank == 0:
        info = {"name": args.name, "data": os.path.abspath(args.data), "prompts": len(rows), "base": base,
                "args": vars(args), "prompts_per_step": prompts_per_step, "steps": trainer.state.global_step,
                "seconds": round(dt, 1), "seconds_per_step": round(dt / max(1, trainer.state.global_step), 2),
                "train_loss": res.training_loss, "peak_mem_gib_per_gpu_torch": peaks, "host": socket.gethostname(),
                "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "vcb_version": git_rev(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "vc_version": git_rev(P.VC_CODE), "python": sys.version.split()[0]}
        with open(f"{out}/run{'_resume' if args.resume else ''}.json", "w") as f:
            json.dump(info, f, indent=1)
        print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
