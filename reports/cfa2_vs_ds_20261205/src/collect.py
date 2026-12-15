"""Numbers for the CF* (cf_a2) vs CF*+DS (cf_a2_demo_siglip) report. Reads only:
  configs, parameter counts   contextflow_pi05/code (get_config, abstract init with nnx.eval_shape on CPU)
  closed loop, unperturbed    contextflow_pi05/outputs/eval/<model>_19999/{task,none,mismatch} (Spatial original renderer,
                              Object colour fix)
  layout perturbations        layout_test/outputs/eval/<model>/<none|shift5|shift10|swap>/<suite>/task_XX[.layout].json
  demo part swaps             demo_swap/outputs/eval/<model>/<condition>/<suite>/task_XX.json
  offline demo probe          contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt, CFA2.md (cf_a2)
  training                    contextflow_pi05/logs/train_<model>.log; GPU counts in contextflow_pi05/PROGRESS.md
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
LT = ZW / "layout_test/outputs/eval"
DS = ZW / "demo_swap/outputs/eval"
MODELS = ("cf_a2", "cf_a2_demo_siglip")
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5),
         "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD = ("S1", "S2", "O1", "O2")
PERTURB = {"none": HELD, "shift5": HELD, "shift10": HELD, "swap": ("O1", "O2")}
SWAPS = ("all_task", "img_mm", "state_mm", "act_mm", "state_act_mm", "all_mm")
GROUPS = ("siglip", "demo_siglip", "ctx_layers", "ctx_embedder", "compressors", "ae_base", "ae_lora", "proj")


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
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def _file(base: pathlib.Path, key: str, layout: bool = False) -> pathlib.Path:
    suite, tid = TASKS[key]
    return base / suite / f"task_{tid:02d}{'.layout' if layout else ''}.json"


def _trials(p: pathlib.Path) -> dict[int, dict]:
    d = json.loads(p.read_text())
    if "args" in d:
        a = d["args"]
        assert d["num_trials"] == 50 and a["seed"] == 7 and a["init_offset"] == 0 and a["replan_steps"] == 5, p
    return {int(t["init_state"]): t for t in d["trials"]}


def _compare(fa, fb, keys) -> dict:
    """Per task and pooled: successes of both models and the paired McNemar (pairs = init states)."""
    out, sa, sb, oa, ob = {}, 0, 0, 0, 0
    for k in keys:
        a, b = _trials(fa(k)), _trials(fb(k))
        ka, kb = sum(t["success"] for t in a.values()), sum(t["success"] for t in b.values())
        xa = sum(a[i]["success"] and not b[i]["success"] for i in a)
        xb = sum(b[i]["success"] and not a[i]["success"] for i in a)
        out[k] = {"cf_a2": ka, "ds": kb, "only_cf_a2": xa, "only_ds": xb, "p": mcnemar(xa, xb), "n": len(a)}
        sa, sb, oa, ob = sa + ka, sb + kb, oa + xa, ob + xb
    out["all"] = {"cf_a2": sa, "ds": sb, "only_cf_a2": oa, "only_ds": ob, "p": mcnemar(oa, ob), "n": 50 * len(keys)}
    return out


def closed_loop() -> dict:
    run = {m: CF / f"outputs/eval/{m}_19999" for m in MODELS}
    out = {"own_renderer": _compare(lambda k: _file(run["cf_a2"] / "task", k), lambda k: _file(run["cf_a2_demo_siglip"] / "task", k), HELD)}
    out["ds_no_demo"] = {c: sum(json.loads(_file(run["cf_a2_demo_siglip"] / c, k).read_text())["num_success"] for k in HELD)
                         for c in ("none", "mismatch")}
    out["layout"], out["layout_train"], out["fate"] = {}, {}, {}
    for p, keys in PERTURB.items():
        out["layout"][p] = _compare(lambda k: _file(LT / "cf_a2" / p, k), lambda k: _file(LT / "cf_a2_demo_siglip" / p, k), keys)
        tk = ("TO1", "TO2")
        out["layout_train"][p] = _compare(lambda k: _file(LT / "cf_a2" / p, k), lambda k: _file(LT / "cf_a2_demo_siglip" / p, k), tk)
    for m in MODELS:
        out["fate"][m] = {}
        for p in ("shift5", "shift10", "swap"):
            c = collections.Counter()
            for k in PERTURB[p]:
                n0, rp = _trials(_file(LT / m / "none", k)), _trials(_file(LT / m / p, k))
                lp = {int(t["init_state"]): t for t in json.loads(_file(LT / m / p, k, layout=True).read_text())["trials"]}
                for i, t in n0.items():
                    if not t["success"]:
                        continue
                    c["base"] += 1
                    fc = lp[i].get("first_close")
                    c["kept" if rp[i]["success"] else "no_close" if fc is None
                      else "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new_fail"] += 1
            out["fate"][m][p] = dict(c)
    out["swap_demo"] = {}
    for m in MODELS:
        out["swap_demo"][m] = {}
        for c in SWAPS:
            ts = [_trials(_file(DS / m / c, k)) for k in HELD]
            out["swap_demo"][m][c] = {"success": sum(t["success"] for d in ts for t in d.values()),
                                      "other": sum(bool(t.get("other_success")) for d in ts for t in d.values())}
    out["swap_demo_pairs"] = {c: _compare(lambda k: _file(DS / "cf_a2" / c, k), lambda k: _file(DS / "cf_a2_demo_siglip" / c, k),
                                          HELD)["all"] for c in SWAPS}
    out["src"] = {"own_renderer": [rel(run[m]) for m in MODELS], "layout": rel(LT),
                  "demo_swap": rel(DS)}
    return out


def probes() -> dict:
    ds = {}
    for line in (CF / "outputs/report/demo_probe_cf_a2_demo_siglip.txt").read_text().splitlines():
        m = re.match(r"cf_a2_demo_siglip (\S+): true demo: .*? images from other task: MAE [\d.]+, change ([\d.]+) \| "
                     r"states\+actions from other task: MAE [\d.]+, change ([\d.]+) \| no demo \(masked\): MAE [\d.]+, change ([\d.]+)", line)
        if m:
            ds[m.group(1)] = {"images": float(m.group(2)), "state_actions": float(m.group(3)), "masked": float(m.group(4))}
    md = (CF / "outputs/report/CFA2.md").read_text()
    m = re.search(r"^\| cf_a2 \| [\d.]+ / [\d.]+ / [\d.]+ \| ([\d.]+)-([\d.]+) \| ([\d.]+) \|$", md, re.M)
    a2 = {"images": (float(m.group(1)), float(m.group(2))), "state_actions_S1": float(m.group(3))}
    return {"ds": ds, "cf_a2": a2, "src": [rel(CF / "outputs/report/demo_probe_cf_a2_demo_siglip.txt"), rel(CF / "outputs/report/CFA2.md")]}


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


def code() -> dict:
    import flax.nnx as nnx
    import jax
    import numpy as np

    from contextflow.config import get_config
    from openpi.models import gemma as _gemma

    cfgs = {m: get_config(m) for m in MODELS}

    def fields(o):
        return {f.name: repr(getattr(o, f.name)) for f in dataclasses.fields(o)}

    ta, tb = (fields(cfgs[m]) for m in MODELS)
    ma, mb = (fields(cfgs[m].model) for m in MODELS)
    out = {"train_diff": {k: [ta[k], tb[k]] for k in ta if k not in ("name", "model") and ta[k] != tb[k]},
           "model_diff": {k: [ma[k], mb[k]] for k in ma if ma[k] != mb[k]},
           "train": {m: {"steps": c.num_train_steps, "batch": c.batch_size, "ema": c.ema_decay, "seed": c.seed,
                         "n_tasks": len(c.train_task_ids())} for m, c in cfgs.items()},
           "gemma": {}, "params": {}}
    for v in ("gemma_2b_mlp4096", "gemma_300m_lora"):
        g = _gemma.get_config(v)
        lora = getattr(g, "lora_configs", {}) or {}
        out["gemma"][v] = {"width": g.width, "depth": g.depth, "mlp": g.mlp_dim, "heads": g.num_heads, "kv_heads": g.num_kv_heads,
                           "lora_rank": {k: c.rank for k, c in lora.items()}}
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
            elif path.startswith("demo_img"):
                g = "demo_siglip"
            elif path.startswith("PaliGemma/llm"):
                g = ("ae_lora" if "lora" in path else "ae_base" if re.search(r"_1(/|$)", path)
                     else "ctx_embedder" if "embedder" in path else "ctx_layers")
            elif path.startswith("demo_"):
                g = "compressors"
            else:
                g = "proj"
            cnt[(g, k in frozen)] += int(np.prod(v.value.shape))
        out["params"][m] = {f"{g}|{'frozen' if fr else 'train'}": n for (g, fr), n in sorted(cnt.items())}
    return out


def collect() -> dict:
    return {"code": code(), "closed_loop": closed_loop(), "probes": probes(), "train": {m: train_log(m) for m in MODELS}}


def params_of(n: dict, m: str, group: str) -> tuple[int, bool]:
    for k, v in n["code"]["params"][m].items():
        g, fr = k.split("|")
        if g == group:
            return v, fr == "frozen"
    return 0, False


def totals(n: dict, m: str) -> tuple[int, int]:
    p = n["code"]["params"][m]
    return (sum(v for k, v in p.items() if k.endswith("|train")), sum(v for k, v in p.items() if k.endswith("|frozen")))
