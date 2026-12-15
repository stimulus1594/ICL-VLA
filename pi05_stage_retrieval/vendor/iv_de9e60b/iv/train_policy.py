"""Full fine-tuning of Qwen3-VL-4B-Instruct as R1 / R2 / R3 (GOAL.md 4.2, 4.4). VLM environment, 8 GPUs:

  torchrun --nproc_per_node 8 -m iv.train_policy --kind r3 --steps S --out outputs/policy/r3

Recipe (paper: AdamW, weight decay 0.01, peak lr 2e-5, linear warmup then cosine; ours where it says nothing):
global batch 64 (8 GPUs x micro-batch x accumulation), warmup 3% of S, cosine to 0 at S, bf16 compute with fp32
master weights (FSDP2 fully_shard per decoder layer and per vision block, MixedPrecisionPolicy bf16 / fp32
reduce), gradient checkpointing, gradient clipping 1.0, AdamW betas (0.9, 0.999), eps 1e-8. Loss: token-level mean
of the cross-entropy over the global batch's target tokens (the assistant's unmasked action tokens and its
<|im_end|>), computed in fp32 on those positions only. The [MASK] token is added to the tokenizer (id 151669, inside
the 151,936-row embedding matrix, which is not resized).
Data: R2 / R3 every frame of the policy split (146,036 queries); R1, which has no library, every frame of the
library and the policy splits (207,681 queries, GOAL.md 3.1). Shuffled once per pass with seed 0 + pass; step s
takes the samples s*64 .. s*64+63 of that sequence (rank r its 8). The masking ratio's random generator is seeded by
(seed, pass, position) so a sample is the same however the run is split or resumed.
Checkpoints: HF format (bf16, with the processor and the tokenizer incl. [MASK]) at the steps of --save_steps (S/2
and S); a sharded resume checkpoint (torch.distributed.checkpoint: model + optimizer + step) every --resume_every
steps, the newest kept. Training log: <out>/train_log.jsonl (step, loss, grad norm, lr, tokens, seconds).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import time

import numpy as np

from iv.consts import DATA, MODELS, OUTPUTS

GLOBAL_BATCH = 64
R1_SPLITS = ("library", "policy")  # R1 has no library, so it trains on both (GOAL.md 3.1)


class PolicySamples:
    """torch Dataset over (position in the run's sample sequence) for one rank."""

    def __init__(self, kind: str, order: np.ndarray, queries: np.ndarray, top3, base: str, seed: int,
                 n_per_pass: int):
        self.kind, self.order, self.queries, self.top3 = kind, order, queries, top3
        self.base, self.seed, self.n_per_pass = base, seed, n_per_pass
        self.corpus = self.processor = None

    def _init(self):
        from transformers import AutoProcessor

        from iv.consts import IMG
        from iv.policy_data import Corpus, add_mask_token, set_pixels

        self.corpus = Corpus()
        self.processor = AutoProcessor.from_pretrained(self.base)
        set_pixels(self.processor, IMG * IMG)
        self.mask_id = add_mask_token(self.processor.tokenizer)
        self.im_start = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")

    def __len__(self):
        return len(self.order)

    def __getitem__(self, pos: int):
        from iv.policy_data import build_messages, tokenize

        if self.corpus is None:
            self._init()
        gpos = int(self.order[pos][0])  # position in the global sample sequence
        qi = int(self.order[pos][1])
        ep, f = (int(x) for x in self.queries[qi])
        demo_ids = None if self.kind == "r1" else self.top3[qi]
        msgs, _ = build_messages(self.corpus, self.kind, ep, f, demo_ids)
        rng = random.Random(hash((self.seed, gpos)) & 0xFFFFFFFF)
        mask_id = self.mask_id if self.kind in ("r1", "r3") else None
        s = tokenize(self.processor, msgs, mask_id, rng, im_start_id=self.im_start)
        s["query"] = qi
        return s


def sample_sequence(n_queries: int, steps: int, seed: int) -> np.ndarray:
    """[steps * 64, 2]: (global position, query index); a new permutation (seed + pass) every pass."""
    need = steps * GLOBAL_BATCH
    out, p = [], 0
    while sum(len(x) for x in out) < need:
        out.append(np.random.default_rng(seed + p).permutation(n_queries))
        p += 1
    q = np.concatenate(out)[:need]
    return np.stack([np.arange(need), q], axis=1)


def lr_at(step: int, steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["r1", "r2", "r3"], required=True)
    p.add_argument("--base", default=str(MODELS / "Qwen3-VL-4B-Instruct"))
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--save_steps", default="", help="comma list of steps for HF checkpoints (default S/2,S)")
    p.add_argument("--resume_every", type=int, default=500)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_frac", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--stop_after", type=int, default=0, help="speed test: exit after this many steps (no saving)")
    p.add_argument("--top3", default=str(DATA / "retrieval" / "policy_top3.npy"))
    a = p.parse_args()
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict,
                                                         get_optimizer_state_dict, set_model_state_dict,
                                                         set_optimizer_state_dict)
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from iv.consts import IMG
    from iv.policy_data import Corpus, add_mask_token, collate, set_pixels

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    assert GLOBAL_BATCH % (world * a.micro_batch) == 0
    accum = GLOBAL_BATCH // (world * a.micro_batch)
    out = pathlib.Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    save_steps = sorted({int(x) for x in a.save_steps.split(",") if x} or {a.steps // 2, a.steps})
    warmup = max(1, int(round(a.warmup_frac * a.steps)))

    def log(msg):
        if rank == 0:
            print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)

    corpus = Corpus()
    queries = corpus.policy_queries(R1_SPLITS if a.kind == "r1" else ("policy",))
    top3 = np.load(a.top3) if a.kind != "r1" else None
    if top3 is not None:
        meta = json.load(open(pathlib.Path(a.top3).with_suffix(".json")))
        assert meta["num_queries"] == len(queries) and top3.shape == (len(queries), 3), (top3.shape, meta)
        assert meta["queries_sha256"] == __import__("hashlib").sha256(queries.tobytes()).hexdigest()
    seq = sample_sequence(len(queries), a.steps, a.seed)
    # rank r takes, in every global step, the samples [r * 8, (r + 1) * 8) of that step
    per_rank = GLOBAL_BATCH // world
    mine = seq.reshape(a.steps, GLOBAL_BATCH, 2)[:, rank * per_rank:(rank + 1) * per_rank].reshape(-1, 2)
    processor = AutoProcessor.from_pretrained(a.base)
    set_pixels(processor, IMG * IMG)
    mask_id = add_mask_token(processor.tokenizer)
    pad_id = processor.tokenizer.pad_token_id
    log(f"kind {a.kind}: {len(queries)} queries, S = {a.steps} steps x {GLOBAL_BATCH} = "
        f"{a.steps * GLOBAL_BATCH / len(queries):.3f} passes; micro-batch {a.micro_batch} x accum {accum} x "
        f"{world} GPUs; warmup {warmup}; saves {save_steps}; [MASK] id {mask_id}")

    model = Qwen3VLForConditionalGeneration.from_pretrained(a.base, dtype=torch.float32)
    assert mask_id < model.get_input_embeddings().weight.shape[0]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    class LossWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, b):
            kw = {k: b[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
            if "mm_token_type_ids" in b:
                kw["mm_token_type_ids"] = b["mm_token_type_ids"]
            h = self.m.model(**kw).last_hidden_state
            lab = b["labels"][:, 1:]
            sel = lab != -100
            hs = h[:, :-1][sel]
            logits = self.m.lm_head(hs).float()
            return torch.nn.functional.cross_entropy(logits, lab[sel], reduction="sum"), int(sel.sum())

    wrapper = LossWrapper(model)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mp_policy=mp)
    for blk in model.model.visual.blocks:
        fully_shard(blk, mp_policy=mp)
    fully_shard(wrapper, mp_policy=mp)
    wrapper.to("cuda")
    params = [q for q in wrapper.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    start = 0
    rdir = out / "resume"
    if (rdir / "step.json").exists():
        st = json.load(open(rdir / "step.json"))
        state = {"model": get_model_state_dict(wrapper), "optim": get_optimizer_state_dict(wrapper, opt)}
        dcp.load(state, checkpoint_id=str(rdir / "dcp"))
        set_model_state_dict(wrapper, state["model"])
        set_optimizer_state_dict(wrapper, opt, state["optim"])
        start = int(st["step"])
        log(f"resumed at step {start}")

    ds = PolicySamples(a.kind, mine, queries, top3, a.base, a.seed, len(queries))

    class StepSampler(torch.utils.data.Sampler):
        def __iter__(self):
            return iter(range(start * per_rank, len(mine)))

        def __len__(self):
            return len(mine) - start * per_rank

    dl = torch.utils.data.DataLoader(ds, batch_size=a.micro_batch, sampler=StepSampler(), num_workers=a.workers,
                                     collate_fn=lambda s: collate(s, pad_id), prefetch_factor=4,
                                     persistent_workers=False)
    it = iter(dl)
    wrapper.train()  # from_pretrained returns eval mode, in which transformers skips gradient checkpointing
    logf = open(out / "train_log.jsonl", "a") if rank == 0 else None
    t_last = time.time()
    for step in range(start, a.steps):
        micro = [next(it) for _ in range(accum)]
        n_tok = torch.tensor([sum(int((m["labels"] != -100).sum()) for m in micro)], device="cuda",
                             dtype=torch.float64)
        dist.all_reduce(n_tok)
        lr = lr_at(step, a.steps, a.lr, warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        tot = torch.zeros((), device="cuda", dtype=torch.float64)
        for m in micro:
            b = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in m.items()}
            loss_sum, _ = wrapper(b)
            (loss_sum * world / n_tok.item()).backward()
            tot += loss_sum.detach().double()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        dist.all_reduce(tot)
        loss = float(tot / n_tok)
        if not math.isfinite(loss) or not math.isfinite(float(gn)):
            log(f"non-finite loss {loss} / grad norm {float(gn)} at step {step}: stopping")
            if rank == 0:
                (out / "ALERT_nonfinite").write_text(json.dumps({"step": step, "loss": loss, "gn": float(gn)}))
            raise SystemExit(3)
        now = time.time()
        rec = {"step": step, "loss": loss, "grad_norm": float(gn), "lr": lr, "tokens": int(n_tok.item()),
               "seconds": round(now - t_last, 3), "masked": sum(int(m["n_masked"]) for m in micro),
               "target": sum(int(m["n_target"]) for m in micro),
               "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        t_last = now
        if rank == 0:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if step % 10 == 0 or step < 20:
                log(f"step {step} loss {loss:.4f} gn {float(gn):.3f} lr {lr:.2e} {rec['seconds']}s "
                    f"mem {rec['max_mem_gb']} GB")
        done = step + 1
        if a.stop_after and done - start >= a.stop_after:
            log(f"speed test: stopping after {a.stop_after} steps")
            break
        if done in save_steps:
            sd = get_model_state_dict(wrapper, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            if rank == 0:
                d = out / f"step_{done}"
                sd = {k[len("m."):] if k.startswith("m.") else k: v.to(torch.bfloat16) for k, v in sd.items()}
                model.save_pretrained(d, state_dict=sd, safe_serialization=True)
                processor.save_pretrained(d)
                json.dump({"step": done, "kind": a.kind, "steps": a.steps, "base": a.base, "mask_id": mask_id,
                           "queries": len(queries), "passes": done * GLOBAL_BATCH / len(queries)},
                          open(d / "ici_vla_train.json", "w"), indent=1)
                log(f"saved {d}")
            dist.barrier()
        if a.resume_every and done % a.resume_every == 0 and done < a.steps:
            state = {"model": get_model_state_dict(wrapper), "optim": get_optimizer_state_dict(wrapper, opt)}
            tmp = out / "resume_tmp"
            if rank == 0 and tmp.exists():
                shutil.rmtree(tmp)
            dist.barrier()
            dcp.save(state, checkpoint_id=str(tmp / "dcp"))
            dist.barrier()
            if rank == 0:
                json.dump({"step": done}, open(tmp / "step.json", "w"))
                if rdir.exists():
                    shutil.rmtree(rdir)
                tmp.rename(rdir)
                log(f"resume checkpoint at step {done}")
            dist.barrier()
    if logf:
        logf.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
