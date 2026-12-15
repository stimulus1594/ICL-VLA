"""Diagnostic: per-token logprobs of vLLM completions vs the HF model's logprobs of the same tokens (one GPU).

  CUDA_VISIBLE_DEVICES=0 python scripts/diag_logprob.py --n 4
Prints the mean / max |difference| per sample, for single-sample forwards and for a left-padded batch.
"""

from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--data", default="/high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/outputs/smoke/train_demo_smoke.jsonl")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--token_ids", action="store_true", help="give vLLM processor-expanded prompt_token_ids (as TRL)")
    ap.add_argument("--collapse", action="store_true", help="with --token_ids: one <|image_pad|> per image")
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("train")
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from vllm import LLM, SamplingParams

    from vc import prompts as PR
    from vcb import chat
    from vcb import trainq as TQ

    rows = TQ.load(args.data)[:args.n]
    proc = AutoProcessor.from_pretrained(P.BASE_MODEL, padding_side="left")
    llm = LLM(model=P.BASE_MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.45,
              limit_mm_per_prompt={"image": {"count": 9, "width": 256, "height": 256}}, seed=0,
              logprobs_mode="processed_logprobs", max_num_batched_tokens=4096)
    parts = [PR.prompt(q, "reason") for q in rows]
    imgs = [chat.load_images(p) for p in parts]
    texts = [chat.prompt_text(proc, p) for p in parts]
    if args.token_ids:
        tok_prompts = []
        for p, im in zip(parts, imgs):
            enc = proc.apply_chat_template([chat.messages(p, im)], tokenize=True, return_dict=True,
                                           add_generation_prompt=True)
            ids = [int(x) for x in enc["input_ids"][0]]
            if args.collapse:
                pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
                ids = [t for i, t in enumerate(ids) if not (t == pad_id and i > 0 and ids[i - 1] == pad_id)]
            tok_prompts.append({"prompt_token_ids": ids, "multi_modal_data": {"image": im}, "_full": list(enc["input_ids"][0])})
        vin = [{k: v for k, v in x.items() if k != "_full"} for x in tok_prompts]
        print("prompt_token_ids lengths", [len(x["prompt_token_ids"]) for x in tok_prompts])
    else:
        vin = [{"prompt": t, "multi_modal_data": {"image": im}} for t, im in zip(texts, imgs)]
    outs = llm.generate(vin,
                        SamplingParams(temperature=1.0, max_tokens=128, logprobs=0, seed=0), use_tqdm=False)
    if args.token_ids:
        print("returned prompt_token_ids == processor expanded ids:",
              [list(o.prompt_token_ids) == [int(t) for t in x["_full"]] for o, x in zip(outs, tok_prompts)],
              [len(o.prompt_token_ids) for o in outs])
    model = AutoModelForImageTextToText.from_pretrained(P.BASE_MODEL, dtype=torch.bfloat16,
                                                        attn_implementation=args.attn).cuda().eval()

    def hf_logps(batch_idx):
        enc = proc(text=[texts[i] for i in batch_idx], images=[imgs[i] for i in batch_idx], padding=True,
                   return_tensors="pt")
        comp = [list(outs[i].outputs[0].token_ids) for i in batch_idx]
        L = max(len(c) for c in comp)
        cids = torch.full((len(comp), L), proc.tokenizer.pad_token_id)
        cmask = torch.zeros((len(comp), L), dtype=torch.long)
        for j, c in enumerate(comp):
            cids[j, :len(c)] = torch.tensor(c)
            cmask[j, :len(c)] = 1
        ids = torch.cat([enc["input_ids"], cids], 1).cuda()
        att = torch.cat([enc["attention_mask"], cmask], 1).cuda()
        mm = torch.cat([enc["mm_token_type_ids"], torch.zeros_like(cids)], 1).cuda()
        with torch.no_grad():
            lo = model(input_ids=ids, attention_mask=att, mm_token_type_ids=mm,
                       pixel_values=enc["pixel_values"].cuda(), image_grid_thw=enc["image_grid_thw"].cuda()).logits
        P_ = enc["input_ids"].shape[1]
        lp = torch.log_softmax(lo[:, P_ - 1:-1].float(), -1)
        res = []
        for j, c in enumerate(comp):
            got = lp[j, torch.arange(len(c)), torch.tensor(c)].cpu()
            ref = torch.tensor([list(d.values())[0].logprob for d in outs[batch_idx[j]].outputs[0].logprobs])
            dif = (got - ref).abs()
            res.append({"n": len(c), "mean_abs": round(float(dif.mean()), 4), "max_abs": round(float(dif.max()), 3)})
        return res

    print("single", json.dumps([hf_logps([i])[0] for i in range(len(rows))]))
    print("batch ", json.dumps(hf_logps(list(range(len(rows))))))


if __name__ == "__main__":
    main()
