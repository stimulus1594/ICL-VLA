"""Train the RD-Encoder by iterative contrastive mining (GOAL.md 4.1, paper section 3.3). VLM environment, 8 GPUs:

  torchrun --nproc_per_node 8 -m iv.train_retriever --out outputs/retriever

Anchors: the micro-demos of the retriever split (training tasks, positions 10-14); candidates: the library
micro-demos (positions 0-9). Subtask key = (task_index, the segment number of the micro-demo's start frame).
Each round r = 1..5:
  1. embed anchors, candidates and the offline val micro-demos with the current encoder (r = 1: the raw
     Qwen3-VL-Embedding-2B); Recall@1 / @5 on val (ground truth fixed in advance: the library segment with the same
     subtask key and the lowest DTW cost; retrieval over the whole training library);
  2. mine: pool = the 64 library segments of the anchor's task with the highest cosine; positive = the pool member
     with the anchor's subtask key and the lowest DTW cost (none with that key: the pool's lowest DTW); negatives =
     up to 15 pool members with the key and the highest DTW, filled with the task's other segments (pool members
     first, by cosine; then the rest of the task), the count of same-key negatives is recorded per anchor;
  3. if r > 1 and fewer than 5% of the anchors changed their positive: stop (the encoder of round r - 1 is final);
  4. train 2 passes over the anchors: InfoNCE at temperature 0.07, global batch 128 anchors (16 per GPU; the last
     partial batch of a pass is dropped), the candidates of a batch = the union of its anchors' positives and
     negatives (embedded with gradients, spread over the GPUs and all-gathered), every anchor scored against all of
     them; AdamW lr 1e-5 (constant after a 5-step warmup in round 1), weight decay 0.01, bf16 autocast, gradient
     clipping 1.0, gradient checkpointing;
  5. save the encoder of round r (outputs/retriever/round_<r>, HF format).
Round summaries go to outputs/retriever/rounds.json (Recall, positive changes, negatives short of 15).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import time

import numpy as np

from iv.consts import MODELS, OUTPUTS

POOL = 64
N_NEG = 15
TAU = 0.07
GLOBAL_BATCH = 128
LR = 1e-5
EPOCHS_PER_ROUND = 2
MAX_ROUNDS = 5
STOP_CHANGE = 0.05
WARMUP = 5


def log(msg: str) -> None:
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def items_of(corpus, demo_ids) -> list[dict]:
    return [corpus.demo(int(i)) for i in demo_ids]


def keys_of(corpus, demo_ids) -> list[tuple[int, int]]:
    return [(corpus.demos[i]["task_index"], corpus.demos[i]["subtask"]) for i in demo_ids]


def trajs_of(corpus, demo_ids) -> np.ndarray:
    from iv.retriever import ee_traj

    return np.stack([ee_traj(corpus, corpus.demos[i]["episode_index"], corpus.demos[i]["start"]) for i in demo_ids])


def dist_embed(enc, corpus, demo_ids, rank: int, world: int, batch: int = 64) -> np.ndarray:
    """Embed demo_ids spread over the ranks, gathered on every rank (no grad)."""
    import torch
    import torch.distributed as dist

    n = len(demo_ids)
    per = (n + world - 1) // world
    mine = list(demo_ids[rank * per:(rank + 1) * per])
    e = enc.embed(items_of(corpus, mine), batch_size=batch) if mine else np.zeros((0, 2048), np.float32)
    t = torch.zeros((per, e.shape[1] if len(e) else 2048), dtype=torch.float32, device="cuda")
    if len(e):
        t[:len(e)] = torch.from_numpy(e).cuda()
    out = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(out, t)
    return torch.cat(out)[:n].cpu().numpy()


def recall(val_ids, lib_ids, val_emb, lib_emb, gt: dict) -> dict:
    sims = val_emb @ lib_emb.T
    order = np.argsort(-sims, axis=1)
    pos = {d: j for j, d in enumerate(lib_ids)}
    hits1 = hits5 = n = 0
    for i, v in enumerate(val_ids):
        g = gt.get(int(v))
        if g is None:
            continue
        n += 1
        top = order[i, :5]
        hits1 += int(top[0] == pos[g])
        hits5 += int(pos[g] in top)
    return {"recall@1": hits1 / n, "recall@5": hits5 / n, "n": n}


def mine(anchor_ids, lib_ids, a_emb, l_emb, a_keys, l_keys, a_traj, l_traj, a_task, l_task) -> list[dict]:
    from iv.retriever import dtw_many

    lib_by_task: dict[int, list[int]] = {}
    for j, t in enumerate(l_task):
        lib_by_task.setdefault(int(t), []).append(j)
    out = []
    for i, a in enumerate(anchor_ids):
        cand = np.asarray(lib_by_task[int(a_task[i])])
        sims = l_emb[cand] @ a_emb[i]
        order = cand[np.argsort(-sims)]
        pool = order[:POOL]
        cost = dtw_many(a_traj[i], l_traj[pool])
        same = np.asarray([l_keys[j] == a_keys[i] for j in pool])
        if same.any():
            k = np.flatnonzero(same)
            pos = int(pool[k[np.argmin(cost[k])]])
        else:
            pos = int(pool[np.argmin(cost)])
        same_neg = [int(pool[j]) for j in np.flatnonzero(same)[np.argsort(-cost[same])] if pool[j] != pos][:N_NEG]
        negs = list(same_neg)
        for j in list(pool) + list(order[POOL:]):  # fill: the task's other segments, pool first (by cosine)
            if len(negs) >= N_NEG:
                break
            j = int(j)
            if j != pos and j not in negs and l_keys[j] != a_keys[i]:
                negs.append(j)
        out.append({"anchor": int(a), "pos": int(lib_ids[pos]), "negs": [int(lib_ids[j]) for j in negs],
                    "n_same_key_negs": len(same_neg), "same_key_in_pool": int(same.sum()),
                    "pos_dtw": float(cost[list(pool).index(pos)])})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(MODELS / "Qwen3-VL-Embedding-2B"))
    p.add_argument("--out", default=str(OUTPUTS / "retriever"))
    p.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop training a round after this many steps")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    import torch.distributed as dist
    import torch.distributed.nn.functional as dnn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import Qwen3VLForConditionalGeneration

    from iv.policy_data import Corpus
    from iv.retriever import Encoder, dtw_many

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.manual_seed(a.seed)
    out = pathlib.Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus()
    demos = corpus.demos
    anchor_ids = [d["id"] for d in demos if d["split"] == "retriever"]
    lib_ids = [d["id"] for d in demos if d["split"] == "library"]
    val_ids = [d["id"] for d in demos if d["split"] == "val"]
    a_keys, l_keys, v_keys = keys_of(corpus, anchor_ids), keys_of(corpus, lib_ids), keys_of(corpus, val_ids)
    a_task = np.asarray([k[0] for k in a_keys])
    l_task = np.asarray([k[0] for k in l_keys])
    a_traj, l_traj, v_traj = trajs_of(corpus, anchor_ids), trajs_of(corpus, lib_ids), trajs_of(corpus, val_ids)
    # Recall ground truth (fixed): library segment with the same subtask key and the lowest DTW
    gt = {}
    for i, v in enumerate(val_ids):
        same = [j for j, k in enumerate(l_keys) if k == v_keys[i]]
        if same:
            c = dtw_many(v_traj[i], l_traj[same])
            gt[int(v)] = int(lib_ids[same[int(np.argmin(c))]])
    log(f"{len(anchor_ids)} anchors, {len(lib_ids)} library segments, {len(val_ids)} val queries "
        f"({len(gt)} with a same-key library segment)")

    model = Qwen3VLForConditionalGeneration.from_pretrained(a.base, dtype=torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.cuda()
    enc = Encoder(a.base, device="cuda", model=model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, betas=(0.9, 0.999))
    ddp = DDP(model.model, device_ids=[local], find_unused_parameters=False)  # the Qwen3VLModel (lm_head unused)
    summary = {"config": {"pool": POOL, "n_neg": N_NEG, "tau": TAU, "global_batch": GLOBAL_BATCH, "lr": LR,
                          "epochs_per_round": EPOCHS_PER_ROUND, "max_rounds": a.rounds, "stop_change": STOP_CHANGE,
                          "warmup_steps": WARMUP, "base": a.base, "anchors": len(anchor_ids),
                          "library": len(lib_ids), "val": len(val_ids), "val_with_gt": len(gt)},
               "rounds": []}
    prev_pos = None
    step_global = 0
    rng = random.Random(a.seed)
    per_rank = GLOBAL_BATCH // world
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        model.eval()
        a_emb = dist_embed(enc, corpus, anchor_ids, rank, world)
        l_emb = dist_embed(enc, corpus, lib_ids, rank, world)
        v_emb = dist_embed(enc, corpus, val_ids, rank, world)
        rec = recall(val_ids, lib_ids, v_emb, l_emb, gt)
        mined = mine(anchor_ids, lib_ids, a_emb, l_emb, a_keys, l_keys, a_traj, l_traj, a_task, l_task)
        pos = np.asarray([m["pos"] for m in mined])
        changed = None if prev_pos is None else float((pos != prev_pos).mean())
        rinfo = {"round": r, "encoder": "raw" if r == 1 else f"round_{r - 1}", "val": rec,
                 "positive_changed": changed, "anchors_short_of_15_same_key_negs":
                     int(sum(m["n_same_key_negs"] < N_NEG for m in mined)),
                 "anchors_without_same_key_in_pool": int(sum(m["same_key_in_pool"] == 0 for m in mined)),
                 "mean_same_key_negs": float(np.mean([m["n_same_key_negs"] for m in mined])),
                 "mine_seconds": round(time.time() - t0, 1)}
        log(f"round {r}: encoder {rinfo['encoder']} val {rec}; positives changed {changed}")
        if rank == 0:
            json.dump(mined, open(out / f"mined_round_{r}.json", "w"))
        if changed is not None and changed < STOP_CHANGE:
            rinfo["stopped"] = True
            summary["rounds"].append(rinfo)
            log(f"stop: {changed:.3f} < {STOP_CHANGE} of the anchors changed their positive")
            break
        prev_pos = pos
        # train
        model.train()
        by_anchor = {m["anchor"]: m for m in mined}
        losses = []
        t1 = time.time()
        n_steps = 0
        for ep in range(EPOCHS_PER_ROUND):
            order = list(anchor_ids)
            rng.shuffle(order)
            for b in range(len(order) // GLOBAL_BATCH):
                if a.max_steps and n_steps >= a.max_steps:
                    break
                batch = order[b * GLOBAL_BATCH:(b + 1) * GLOBAL_BATCH]
                cands = []
                seen = set()
                for x in batch:
                    for c in [by_anchor[x]["pos"]] + by_anchor[x]["negs"]:
                        if c not in seen:
                            seen.add(c)
                            cands.append(c)
                col = {c: j for j, c in enumerate(cands)}
                per_c = (len(cands) + world - 1) // world
                my_anchors = batch[rank * per_rank:(rank + 1) * per_rank]
                my_cands = cands[rank * per_c:(rank + 1) * per_c]
                items = items_of(corpus, my_anchors + my_cands)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = enc.forward(enc.batch(items), base=ddp)
                ea, ec = e[:len(my_anchors)], e[len(my_anchors):]
                pad = per_c - ec.shape[0]
                if pad:
                    ec = torch.cat([ec, torch.zeros((pad, ec.shape[1]), device=ec.device, dtype=ec.dtype)])
                all_c = torch.cat(dnn.all_gather(ec))  # [world * per_c, D], grads flow back to the owners
                valid = torch.zeros(all_c.shape[0], dtype=torch.bool, device=all_c.device)
                for w in range(world):
                    nw = max(0, min(per_c, len(cands) - w * per_c))
                    valid[w * per_c:w * per_c + nw] = True
                idx_of = torch.full((len(cands),), -1, dtype=torch.long)
                for j in range(len(cands)):
                    w, o = divmod(j, per_c)
                    idx_of[j] = w * per_c + o
                logits = (ea @ all_c.T) / TAU
                logits = logits.masked_fill(~valid[None, :], float("-inf"))
                target = torch.tensor([int(idx_of[col[by_anchor[x]["pos"]]]) for x in my_anchors],
                                      device=logits.device)
                loss = torch.nn.functional.cross_entropy(logits, target)
                lr = LR * min(1.0, (step_global + 1) / WARMUP) if r == 1 else LR
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                lv = loss.detach()
                dist.all_reduce(lv)
                losses.append(float(lv) / world)
                step_global += 1
                n_steps += 1
                log(f"  round {r} pass {ep} step {b} loss {losses[-1]:.4f} grad_norm {float(gn):.3f} "
                    f"candidates {len(cands)} lr {lr:.2e}")
        rinfo.update(train_steps=n_steps, loss_first=losses[0] if losses else None,
                     loss_last=losses[-1] if losses else None, losses=losses,
                     train_seconds=round(time.time() - t1, 1))
        summary["rounds"].append(rinfo)
        dist.barrier()
        if rank == 0:
            d = out / f"round_{r}"
            model.save_pretrained(d, safe_serialization=True)
            enc.processor.save_pretrained(d)
            json.dump(summary, open(out / "rounds.json", "w"), indent=1)
        dist.barrier()
    else:
        # all rounds trained: evaluate the last encoder
        model.eval()
        l_emb = dist_embed(enc, corpus, lib_ids, rank, world)
        v_emb = dist_embed(enc, corpus, val_ids, rank, world)
        summary["final_val"] = {"encoder": f"round_{a.rounds}", "val": recall(val_ids, lib_ids, v_emb, l_emb, gt)}
        log(f"final encoder round_{a.rounds}: {summary['final_val']}")
    last = max((x["round"] for x in summary["rounds"] if "train_steps" in x), default=None)
    summary["final_encoder"] = None if last is None else f"round_{last}"
    if rank == 0:
        json.dump(summary, open(out / "rounds.json", "w"), indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
