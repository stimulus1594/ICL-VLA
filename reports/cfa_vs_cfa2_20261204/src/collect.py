"""Numbers for the CF-A vs CF-A2 report. Reads only (nothing is written outside this report directory):
  configs, parameter counts   contextflow_pi05/code (get_config('cf_a' | 'cf_a2'), abstract init with nnx.eval_shape on CPU)
  closed loop, held-out       contextflow_pi05/outputs/eval/cf_a/c1 (Spatial, original renderer),
                              embodied_icl/outputs/cf_colorspace/cf_a_c1 (Object, texture colour fix),
                              contextflow_pi05/outputs/eval/cf_a2_19999/task (Spatial original, Object colour fix)
  closed loop, training tasks contextflow_pi05/outputs/eval/cf_a/c1, layout_test/outputs/eval/cf_a2/none
  demo conditions             contextflow_pi05/outputs/eval/cf_a/c{1,2,3}, demo_swap/outputs/eval/cf_a2/<condition>
  offline probes              embodied_icl/outputs/cf_check/{state_probe,demo_probe}.txt, contextflow_pi05/outputs/report/CFA2.md
  training                    contextflow_pi05/logs/train_cf_a.log, train_cf_a2.log
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
import re
import statistics

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CF = ZW / "contextflow_pi05"
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
MODELS = ("cf_a", "cf_a2")
GROUPS = ("siglip", "ctx_layers", "ctx_embedder", "compressors", "ae_base", "ae_lora", "proj")


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


# ------------------------------------------------------------------------------------------------ closed loop
def held_file(model: str, key: str) -> pathlib.Path:
    suite, tid = HELD[key]
    if model == "cf_a":
        base = CF / "outputs/eval/cf_a/c1" if suite == "libero_spatial" else ZW / "embodied_icl/outputs/cf_colorspace/cf_a_c1"
    else:
        base = CF / "outputs/eval/cf_a2_19999/task"
    return base / suite / f"task_{tid:02d}.json"


def train_file(model: str, key: str) -> pathlib.Path | None:
    suite, tid = TRAIN[key]
    p = (CF / "outputs/eval/cf_a/c1" if model == "cf_a" else ZW / "layout_test/outputs/eval/cf_a2/none") / suite / f"task_{tid:02d}.json"
    return p if p.exists() else None


def trials(p: pathlib.Path) -> dict[int, bool]:
    d = json.loads(p.read_text())
    a = d["args"]
    assert d["num_trials"] == 50 and a["seed"] == 7 and a["init_offset"] == 0 and a["replan_steps"] == 5, p
    return {int(t["init_state"]): bool(t["success"]) for t in d["trials"]}


def closed_loop() -> dict:
    out = {"held": {}, "train": {}, "pairs": {}, "files": {}}
    for m in MODELS:
        out["held"][m], out["train"][m] = {}, {}
        for k in HELD:
            t = trials(held_file(m, k))
            out["held"][m][k] = {"k": sum(t.values()), "n": len(t), "ci": wilson(sum(t.values()), len(t)), "t": t}
            out["files"][f"{m}/{k}"] = rel(held_file(m, k))
        for k in TRAIN:
            f = train_file(m, k)
            if f is None:
                out["train"][m][k] = None
                continue
            t = trials(f)
            out["train"][m][k] = {"k": sum(t.values()), "n": len(t)}
            out["files"][f"{m}/{k}"] = rel(f)
    tot_b = tot_c = 0
    for k in HELD:
        a, b = out["held"]["cf_a"][k]["t"], out["held"]["cf_a2"][k]["t"]
        only_a = sum(a[i] and not b[i] for i in a)
        only_b = sum(b[i] and not a[i] for i in a)
        out["pairs"][k] = {"only_cf_a": only_a, "only_cf_a2": only_b, "p": mcnemar(only_a, only_b)}
        tot_b += only_a
        tot_c += only_b
    out["pairs"]["all"] = {"only_cf_a": tot_b, "only_cf_a2": tot_c, "p": mcnemar(tot_b, tot_c)}
    for m in MODELS:
        for k in HELD:
            del out["held"][m][k]["t"]
        out["held"][m]["total"] = sum(v["k"] for v in out["held"][m].values())
    return out


def demo_conditions() -> dict:
    """CF-A: c1 task demo, c2 demo masked, c3 mismatched demo (original renderer, contextflow_pi05 protocol).
    CF-A2: demo_swap conditions (Spatial original renderer, Object colour fix)."""
    def total(base: pathlib.Path) -> int:
        fs = [base / s / f"task_{t:02d}.json" for s, t in HELD.values()]
        return sum(json.loads(f.read_text())["num_success"] for f in fs)
    a = {c: total(CF / f"outputs/eval/cf_a/{c}") for c in ("c1", "c2", "c3")}
    b = {c: total(ZW / f"demo_swap/outputs/eval/cf_a2/{c}")
         for c in ("all_task", "img_mm", "state_mm", "act_mm", "state_act_mm", "all_mm")}
    return {"cf_a": a, "cf_a2": b, "src": {"cf_a": "contextflow_pi05/outputs/eval/cf_a/c{1,2,3}",
                                           "cf_a2": "demo_swap/outputs/eval/cf_a2/<condition>"}}


# ------------------------------------------------------------------------------------------------ offline probes
def probes() -> dict:
    out = {"state": collections.defaultdict(dict), "demo": collections.defaultdict(dict), "cfa2_md": {}}
    for line in (ZW / "embodied_icl/outputs/cf_check/state_probe.txt").read_text().splitlines():
        m = re.match(r"(\S+)\s+(\S+)\s+(?:held-out|train)\s+MAE\(5\) true state ([\d.]+) \| state from \+40 steps ([\d.]+) "
                     r"\| prediction change ([\d.]+)", line)
        if m:
            out["state"][m.group(1)][m.group(2)] = float(m.group(5))
    for line in (ZW / "embodied_icl/outputs/cf_check/demo_probe.txt").read_text().splitlines():
        m = re.match(r"(\S+) (\S+): true demo: .*? images from other task: MAE [\d.]+, change ([\d.]+) \| states\+actions from "
                     r"other task: MAE [\d.]+, change ([\d.]+) \| no demo \(masked\): MAE [\d.]+, change ([\d.]+)", line)
        if m:
            out["demo"][m.group(1)][m.group(2)] = {"images": float(m.group(3)), "state_actions": float(m.group(4)),
                                                   "masked": float(m.group(5))}
    md = (CF / "outputs/report/CFA2.md").read_text()
    for name in ("cf_a2", "cf_a2_full"):
        m = re.search(rf"^\| {name} \| ([\d.]+) / ([\d.]+) / ([\d.]+) \| ([\d.]+)(?:-([\d.]+))? \| ([\d.]+) \|$", md, re.M)
        lo = float(m.group(4))
        out["cfa2_md"][name] = {"state": {"S1": float(m.group(1)), "O2": float(m.group(2)), "TO1": float(m.group(3))},
                                "images": (lo, float(m.group(5)) if m.group(5) else lo), "state_actions_S1": float(m.group(6))}
    m = re.search(r"^\| cf_a2_full \(full action expert\) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", md, re.M)
    out["cfa2_full_held"] = dict(zip(HELD, map(int, m.groups())))
    out["state"], out["demo"] = dict(out["state"]), dict(out["demo"])
    return out


# ------------------------------------------------------------------------------------------------ training logs
def train_log(name: str) -> dict:
    p = CF / f"logs/train_{name}.log"
    steps, losses, rates, elapsed, host = [], [], [], None, None
    for line in p.read_text(errors="replace").splitlines():
        m = re.match(r"Step (\d+): grad_norm=[\d.]+, loss=([\d.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            losses.append(float(m.group(2)))
            continue
        m = re.search(r"rate:([\d.]+)s/it .*elapsed:(\d+):(\d+):(\d+)", line)
        if m:
            rates.append(float(m.group(1)))
            elapsed = int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        m = re.search(r"Running on: (\S+), config", line)
        if m and host is None:
            host = m.group(1)
    return {"steps": steps, "loss": losses, "median_s_per_step": statistics.median(rates), "wall_h": elapsed / 3600,
            "host": host, "log": rel(p)}


# ------------------------------------------------------------------------------------------------ code
def code() -> dict:
    """Config differences and parameter counts, from the model code itself (CPU, abstract shapes only)."""
    import flax.nnx as nnx
    import jax
    import numpy as np

    from contextflow.config import get_config
    from openpi.models import gemma as _gemma

    cfgs = {m: get_config(m) for m in MODELS}

    def fields(o):
        return {f.name: repr(getattr(o, f.name)) for f in dataclasses.fields(o)}

    ta, tb = fields(cfgs["cf_a"]), fields(cfgs["cf_a2"])
    ma, mb = fields(cfgs["cf_a"].model), fields(cfgs["cf_a2"].model)
    out = {
        "train_diff": {k: [ta[k], tb[k]] for k in ta if k not in ("name", "model") and ta[k] != tb[k]},
        "model_diff": {k: [ma[k], mb[k]] for k in ma if ma[k] != mb[k]},
        "model_same": {k: ma[k] for k in ma if ma[k] == mb[k]},
        "train": {m: {"steps": c.num_train_steps, "batch": c.batch_size, "lr": repr(c.lr_schedule), "ema": c.ema_decay,
                      "seed": c.seed, "split": c.split, "n_tasks": len(c.train_task_ids()), "init": c.init_params}
                  for m, c in cfgs.items()},
        "gemma": {}, "params": {},
    }
    for v in ("gemma_2b", "gemma_2b_mlp4096", "gemma_300m_lora"):
        g = _gemma.get_config(v)
        lora = getattr(g, "lora_configs", {}) or {}
        out["gemma"][v] = {"width": g.width, "depth": g.depth, "mlp": g.mlp_dim, "heads": g.num_heads, "kv_heads": g.num_kv_heads,
                           "head_dim": g.head_dim, "lora_rank": {k: c.rank for k, c in lora.items()}}
    for m, c in cfgs.items():
        model = nnx.eval_shape(lambda c=c: c.model.create(jax.random.key(0)))

        def flat(state):
            fs = state.flat_state()
            return list(fs.items()) if hasattr(fs, "items") else list(fs)

        frozen = {k for k, _ in flat(nnx.state(model, nnx.All(nnx.Param, c.model.get_freeze_filter())))}
        cnt = collections.Counter()
        for k, v in flat(nnx.state(model, nnx.Param)):
            path = "/".join(str(x) for x in k)
            if path.startswith("PaliGemma/img"):
                g = "siglip"
            elif path.startswith("PaliGemma/llm"):
                g = ("ae_lora" if "lora" in path else "ae_base" if re.search(r"_1(/|$)", path)
                     else "ctx_embedder" if "embedder" in path else "ctx_layers")
            elif path.startswith("demo_"):
                g = "compressors"
            else:
                g = "state_proj" if path.startswith("state_proj") else "proj"
            cnt[(g, k in frozen)] += int(np.prod(v.value.shape))
        out["params"][m] = {f"{g}|{'frozen' if fr else 'train'}": n for (g, fr), n in sorted(cnt.items())}
    return out


def collect() -> dict:
    return {"code": code(), "closed_loop": closed_loop(), "demo": demo_conditions(), "probes": probes(),
            "train": {m: train_log(m) for m in MODELS}}


def params_of(n: dict, m: str, group: str) -> tuple[int, bool]:
    """(count, frozen) of one group."""
    for k, v in n["code"]["params"][m].items():
        g, fr = k.split("|")
        if g == group:
            return v, fr == "frozen"
    return 0, False


def totals(n: dict, m: str) -> tuple[int, int]:
    tr = sum(v for k, v in n["code"]["params"][m].items() if k.endswith("|train"))
    fr = sum(v for k, v in n["code"]["params"][m].items() if k.endswith("|frozen"))
    return tr, fr
