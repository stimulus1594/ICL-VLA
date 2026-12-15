"""A evaluation numbers and checks (pi0_check GOAL.md 5, 6, 8 A-M3). Plain Python (json, math); runs in any env.

  python -m pc_numbers check     -> outputs/report/checks.json   (every cell of GOAL.md 5 part A, official-client jobs)
  python -m pc_numbers numbers   -> outputs/report/numbers.json  (every number of REPORT_A.md, with its source file)

Statistics: Wilson 95 % interval; two-sided exact McNemar on pairs (task, init state); decision rules of GOAL.md 6.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import socket
import subprocess
import time

PA = pathlib.Path(__file__).resolve().parents[1]
ZW = PA.parents[1]
CF_GOAL = ZW / "contextflow_pi05" / "GOAL.md"
OUT = PA / "outputs"
EVAL = OUT / "eval"
OC = EVAL / "official_client"
REPORT = OUT / "report"
OFFICIAL_COMMIT = "c6dee891f0afd520aec5a8869891e9b06b99f856"
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4),
         "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD, TRAIN, OBJ, SPA = ["S1", "S2", "O1", "O2"], ["TS1", "TS2", "TO1", "TO2"], ["O1", "O2"], ["S1", "S2"]
TARGET = {"O1": "milk_1", "O2": "tomato_sauce_1"}
BUTTER_OBJ = "butter_1"
BUTTER = "pick up the butter and place it in the basket"
MODELS, STEPS, FINAL = ["a32", "a40"], [10000, 20000, 29999], 29999
SUITES = ["libero_spatial", "libero_object"]
N_TRIALS = 50
# texture colourspaces of the scene with the colour fix, per suite = b0h's layout.json files
# (relayout/outputs/eval/b0h/none/libero_spatial/task_03.layout.json, .../libero_object/task_05.layout.json)
TEXTURES = {"libero_spatial": {"auto": 2, "linear": 14}, "libero_object": {"auto": 2, "linear": 12}}
EVAL_CODE = ["lib/pc_serve.py", "lib/pc_client.py", "lib/pc_eval.py", "lib/pc_official_client.py", "lib/pc_configs.py",
             "scripts/eval_cell.sh", "scripts/official_client_job.sh", "env_server.sh", "env_client.sh",
             "env_official_client.sh"]


def utc() -> str:
    return time.strftime("%F %T", time.gmtime())


def utc_mtime(p) -> str:
    return time.strftime("%F %T", time.gmtime(pathlib.Path(p).stat().st_mtime))


def rel(p) -> str:
    try:
        return str(pathlib.Path(p).resolve().relative_to(PA))
    except ValueError:
        return str(p)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar_exact(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def verdict(diff: int, p: float) -> str:
    """GOAL.md 6, two models: higher / lower if |diff| >= 20 and p < 0.01; no clear difference if |diff| < 10 and
    p >= 0.05; otherwise undecided."""
    if abs(diff) >= 20 and p < 0.01:
        return "高于" if diff > 0 else "低于"
    if abs(diff) < 10 and p >= 0.05:
        return "没有明显差别"
    return "不确定"


def vs_paper(k: int, n: int, paper_k: int) -> str:
    lo, hi = wilson(k, n)
    p = paper_k / n
    if lo <= p <= hi:
        return "和论文一致"
    return "低于论文" if hi < p else "高于论文"


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(PA), *args], capture_output=True, text=True, timeout=60)
    return r.stdout.strip()


# ---------------------------------------------------------------------------------------------------------------------
# cells

def m3_cells() -> list[tuple[str, int, str, str]]:
    cells = []
    for m in MODELS:
        cells += [(m, FINAL, "true", k) for k in HELD + TRAIN]
        cells += [(m, FINAL, i, k) for k in OBJ for i in ("butter", "empty")]
        cells += [(m, s, "true", k) for s in (10000, 20000) for k in HELD]
    return cells


def cell_path(model: str, step: int, instr: str, key: str, root: pathlib.Path | None = None) -> pathlib.Path:
    suite, tid = TASKS[key]
    return (EVAL if root is None else root) / model / str(step) / instr / suite / f"task_{tid:02d}.json"


def load_json(p: pathlib.Path):
    return json.loads(pathlib.Path(p).read_text())


def expected_prompt(instr: str, language: str) -> str:
    return {"true": language, "butter": BUTTER, "empty": ""}[instr]


def check_cell(model: str, step: int, instr: str, key: str, root: pathlib.Path | None = None, n_trials: int = N_TRIALS,
               exp: str = "run") -> list[str]:
    """Problems of one cell (empty list = passes). GOAL.md 5: 50 trials, init states 0-49, seed 7, replan 5; model,
    step, instruction, colour fix and code versions; the prompt the model got equals the condition's."""
    p = cell_path(model, step, instr, key, root)
    lp = p.with_suffix(".layout.json")
    if not p.exists() or not lp.exists():
        return [f"missing {rel(p)} or its layout.json"]
    r, lay = load_json(p), load_json(lp)
    a, d = r["args"], r.get("demo") or {}
    bad = []

    def need(cond, msg):
        if not cond:
            bad.append(msg)

    suite, tid = TASKS[key]
    need(r["suite"] == suite and r["task_id"] == tid, f"task {r['suite']} {r['task_id']}")
    need(r["num_trials"] == n_trials and len(r["trials"]) == n_trials, f"num_trials {r['num_trials']}")
    need([t["init_state"] for t in r["trials"]] == list(range(n_trials)), "init states not 0..n-1")
    need(a.get("seed") == 7 and a.get("replan_steps") == 5 and a.get("init_offset") == 0, "seed / replan / init_offset")
    need(a.get("num_trials") == n_trials, "args.num_trials")
    need(a.get("perturb") == "none" and a.get("layout_eval") == "layout_m1", f"perturb {a.get('perturb')} "
         f"layout_eval {a.get('layout_eval')}")
    need(a.get("render") == "colorspace_linear" and r.get("render") == "colorspace_linear", "render")
    need(lay.get("texture_colorspace") == TEXTURES[suite], f"texture colourspaces {lay.get('texture_colorspace')}")
    need(a.get("model") == model and a.get("config") == f"pc_{model}" and a.get("step") == step,
         f"model / config / step {a.get('model')} {a.get('config')} {a.get('step')}")
    need(a.get("checkpoint") == str(PA / "checkpoints" / f"pc_{model}" / exp / str(step)), f"checkpoint {a.get('checkpoint')}")
    need(a.get("official_commit") == OFFICIAL_COMMIT, "official commit")
    need(a.get("layout_lib_version") == "layout_m1" and a.get("code_cf_version") == "demo_swap_m1",
         "layout_lib / code_cf versions")
    need(a.get("pa_version") == a.get("server_pa_version") and str(a.get("pa_version", "")).startswith("pc_a_m1"),
         f"PA versions client {a.get('pa_version')} server {a.get('server_pa_version')}")
    need(a.get("instruction") == instr, f"instruction {a.get('instruction')}")
    exp_prompt = expected_prompt(instr, r["prompt"])
    need(a.get("instruction_prompt") == exp_prompt and d.get("prompt_sent") == exp_prompt, "prompt sent")
    need(d.get("server_prompts") == {exp_prompt: d.get("num_inferences")}, f"server prompts {d.get('server_prompts')}")
    need(d.get("server_steps") == {str(step): d.get("num_inferences")}, f"server steps {d.get('server_steps')}")
    need(d.get("num_inferences") == sum(t["num_inferences"] for t in r["trials"]), "inference count")
    need(d.get("request_fields") == ["observation/image", "observation/wrist_image", "observation/state", "prompt"],
         "request fields")
    srv = d.get("server") or {}
    need(srv.get("norm_stats_sha256") == a.get("norm_stats_sha256") and srv.get("step") == step, "server metadata")
    lt = lay.get("trials", [])
    need(len(lt) == n_trials and [t["init_state"] for t in lt] == list(range(n_trials)), "layout trials")
    if len(lt) == n_trials:
        need(all(x["done"] == t["success"] and x["policy_steps"] == (t["steps"] + 1 if t["success"] else t["steps"])
                 for x, t in zip(lt, r["trials"])), "layout.json and task json disagree (done / policy steps)")
    return bad


def official_job_paths(suite: str, model: str = "a32") -> tuple[pathlib.Path, pathlib.Path]:
    p = OC / model / f"{suite}.json"
    return p, p.with_suffix(".episodes.json")


def check_official(suite: str, model: str = "a32", step: int = FINAL) -> list[str]:
    p, ep = official_job_paths(suite, model)
    if not p.exists() or not ep.exists():
        return [f"missing {rel(p)} or its episodes.json"]
    r, e = load_json(p), load_json(ep)
    bad = []
    tasks = r["per_task_results"]
    if r["config"].get("seed") != 7 or r["config"].get("num_trials_per_task") != N_TRIALS:
        bad.append(f"config {r['config']}")
    if len(tasks) != 10 or e["num_episodes"] != 10 * N_TRIALS:
        bad.append(f"{len(tasks)} tasks, {e['num_episodes']} episodes")
    by_task: dict[str, list[dict]] = {}
    for x in e["episodes"]:
        by_task.setdefault(x["task"], []).append(x)
    for t in tasks:
        eps = by_task.get(t["task_description"], [])
        if [x["episode"] for x in eps] != list(range(N_TRIALS)):
            bad.append(f"episodes of {t['task_description']}: {len(eps)}")
        if sum(x["success"] for x in eps) != t["successes"]:
            bad.append(f"successes of {t['task_description']}: episodes {sum(x['success'] for x in eps)} != "
                       f"results {t['successes']}")
        s = (e["server"]["tasks"] or {}).get(t["task_description"], {})
        n = s.get("num_inferences")
        if s.get("server_prompts") != {t["task_description"]: n} or s.get("server_steps") != {str(step): n}:
            bad.append(f"server prompts / steps of {t['task_description']}")
        if s.get("request_fields") != sorted(["observation/image", "observation/wrist_image", "observation/state",
                                              "prompt"]):
            bad.append(f"request fields {s.get('request_fields')}")
    md = e["server"].get("metadata") or {}
    if md.get("model") != model or md.get("step") != step or md.get("official_commit") != OFFICIAL_COMMIT:
        bad.append(f"server metadata {md.get('model')} {md.get('step')}")
    if e.get("render") != "colorspace_linear":
        bad.append("render")
    if not str(md.get("pa_version", "")).startswith("pc_a_m1"):
        bad.append(f"server PA version {md.get('pa_version')}")
    return bad


def eval_code_unchanged(version: str) -> bool:
    """The evaluation code at `version` (git describe of $PA) equals the one at tag pc_a_m1."""
    m = re.match(r"^pc_a_m1(?:-\d+-g([0-9a-f]+))?(-dirty)?$", version or "")
    if not m or m.group(2):
        return False
    rev = m.group(1) or "pc_a_m1"
    return git("diff", "pc_a_m1", rev, "--", *EVAL_CODE) == ""


def cmd_check(args) -> dict:
    res = {"time_utc": utc(), "host": socket.gethostname(), "cells": {}, "official_client": {}}
    versions = set()
    for c in m3_cells():
        name = "/".join(map(str, c))
        bad = check_cell(*c)
        res["cells"][name] = {"path": rel(cell_path(*c)), "ok": not bad, "problems": bad}
        if cell_path(*c).exists():
            versions.add(load_json(cell_path(*c))["args"].get("pa_version"))
    for s in SUITES:
        bad = check_official(s)
        res["official_client"][s] = {"path": rel(official_job_paths(s)[0]), "ok": not bad, "problems": bad}
        p = official_job_paths(s)[1]
        if p.exists():
            versions.add((load_json(p)["server"].get("metadata") or {}).get("pa_version"))
    res["pa_versions"] = {v: eval_code_unchanged(v) for v in sorted(x for x in versions if x)}
    res["n_cells"], res["n_ok"] = len(res["cells"]), sum(v["ok"] for v in res["cells"].values())
    res["all_ok"] = (res["n_ok"] == res["n_cells"] and all(v["ok"] for v in res["official_client"].values())
                     and all(res["pa_versions"].values()))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"cells {res['n_ok']}/{res['n_cells']} ok; official client "
          f"{[(s, v['ok']) for s, v in res['official_client'].items()]}; PA versions {res['pa_versions']}; "
          f"all_ok {res['all_ok']}")
    for k, v in list(res["cells"].items()) + list(res["official_client"].items()):
        if not v["ok"]:
            print("  ", k, v["problems"][:5])
    return res


# ---------------------------------------------------------------------------------------------------------------------
# numbers

def paper_values() -> dict:
    """The paper's pi0 row (only the training tasks, instruction only) of $CF/GOAL.md section 1.3, % -> successes /50."""
    lines = CF_GOAL.read_text().splitlines()
    for i, line in enumerate(lines, 1):
        if line.startswith("| π0（只在训练任务上微调，只给指令）"):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            pct = dict(zip(["S1", "S2", "Spatial", "O1", "O2", "Object", "mean"], map(float, cols[1:8])))
            return {"source": str(CF_GOAL), "line": i, "row": line, "percent": pct,
                    "successes_of_50": {k: round(pct[k] / 100 * 50) for k in HELD}}
    raise RuntimeError("paper row not found")


def cell_numbers(model: str, step: int, instr: str, key: str, root: pathlib.Path | None = None) -> dict | None:
    p = cell_path(model, step, instr, key, root)
    if not p.exists():
        return None
    r = load_json(p)
    succ = [bool(t["success"]) for t in r["trials"]]
    k, n = sum(succ), len(succ)
    out = {"path": rel(p), "k": k, "n": n, "rate": k / n, "wilson": wilson(k, n), "success": succ,
           "steps": [t["steps"] for t in r["trials"]], "prompt": r["prompt"], "instruction": instr,
           "prompt_sent": (r.get("demo") or {}).get("prompt_sent")}
    lp = p.with_suffix(".layout.json")
    if lp.exists():
        out["layout_path"] = rel(lp)
        out["where"] = destination(load_json(lp), key)
    return out


def destination(lay: dict, key: str) -> dict:
    """GOAL.md 6, question 6: per trial the object nearest to the gripper at the first close
    (min of first_close.dist_objects_now without the basket; "no_close" if the gripper never closed), the lifted
    objects and the objects in the basket at the end (goal_predicates at_end)."""
    nearest, lifted, basket = {}, {}, {}
    per = []
    for t in lay["trials"]:
        fc = t.get("first_close")
        if fc is None:
            nn = "no_close"
        else:
            d = {o: v for o, v in fc["dist_objects_now"].items() if not o.startswith("basket")}
            nn = min(d, key=d.get)
        nearest[nn] = nearest.get(nn, 0) + 1
        for o in t.get("lifted") or []:
            lifted[o] = lifted.get(o, 0) + 1
        inb = [o for o, g in (t.get("goal_predicates") or {}).items() if g.get("at_end")]
        for o in inb:
            basket[o] = basket.get(o, 0) + 1
        per.append({"init_state": t["init_state"], "nearest": nn, "lifted": t.get("lifted") or [], "in_basket": inb,
                    "done": t.get("done")})
    n = len(lay["trials"])
    tgt = TARGET.get(key)
    return {"n": n, "nearest": dict(sorted(nearest.items(), key=lambda kv: -kv[1])), "lifted": lifted,
            "in_basket": basket, "target": tgt, "nearest_target": nearest.get(tgt, 0) if tgt else None,
            "nearest_butter": nearest.get(BUTTER_OBJ, 0), "trials": per}


def where_rule(w: dict) -> dict:
    """GOAL.md 6 question 6 for one model and one O task; w[instr] = destination()."""
    t, b = w.get("true"), w.get("butter")
    res = {}
    if t and b:
        res["by_name"] = t["nearest_target"] / t["n"] >= 0.5 and b["nearest_butter"] / b["n"] >= 0.5
    if all(w.get(i) for i in ("true", "butter", "empty")):
        modes = {i: max(w[i]["nearest"].items(), key=lambda kv: kv[1]) for i in ("true", "butter", "empty")}
        same = len({m[0] for m in modes.values()}) == 1
        obj = modes["true"][0]
        frac = {i: w[i]["nearest"].get(obj, 0) / w[i]["n"] for i in ("true", "butter", "empty")}
        spread = max(frac.values()) - min(frac.values())
        res.update({"modes": {i: list(m) for i, m in modes.items()}, "same_mode": same, "mode_object": obj,
                    "mode_fraction": frac, "max_pairwise_diff_pp": round(100 * spread, 1),
                    "ignores_name": same and spread < 0.20})
    if res.get("by_name"):
        res["conclusion"] = "按物体名找目标"
    elif res.get("ignores_name"):
        res["conclusion"] = "不看物体名"
    else:
        res["conclusion"] = "其他（照实写）"
    return res


def paired(a: dict, b: dict) -> dict:
    """a vs b over the same (task, init state) pairs: n10 = a succeeds and b fails."""
    assert len(a["success"]) == len(b["success"])
    n10 = sum(x and not y for x, y in zip(a["success"], b["success"]))
    n01 = sum(y and not x for x, y in zip(a["success"], b["success"]))
    return {"a": a["k"], "b": b["k"], "n": len(a["success"]), "n10": n10, "n01": n01}


def combine(rows: list[dict]) -> dict:
    out = {"a": 0, "b": 0, "n": 0, "n10": 0, "n01": 0}
    for r in rows:
        for k in out:
            out[k] += r[k]
    out["diff"] = out["a"] - out["b"]
    out["p"] = mcnemar_exact(out["n10"], out["n01"])
    out["verdict"] = verdict(out["diff"], out["p"])
    return out


def group(C: dict, keys: list[str]) -> dict | None:
    cs = [C.get(k) for k in keys]
    if any(c is None for c in cs):
        return None
    k, n = sum(c["k"] for c in cs), sum(c["n"] for c in cs)
    return {"k": k, "n": n, "rate": k / n, "wilson": wilson(k, n), "keys": keys}


def official_numbers(model: str = "a32") -> dict:
    out = {}
    for s in SUITES:
        p, ep = official_job_paths(s, model)
        if not p.exists() or not ep.exists():
            continue
        r, e = load_json(p), load_json(ep)
        by_task: dict[str, list[bool]] = {}
        for x in e["episodes"]:
            by_task.setdefault(x["task"], []).append(bool(x["success"]))
        out[s] = {"path": rel(p), "episodes_path": rel(ep), "total": r["summary"]["total_successes"],
                  "episodes": r["summary"]["total_episodes"],
                  "tasks": {t["task_id"]: {"task": t["task_description"], "k": t["successes"], "n": t["episodes"],
                                           "success": by_task.get(t["task_description"])}
                            for t in r["per_task_results"]}}
    return out


def train_numbers() -> dict:
    out = {}
    for cfg in ("pc_a32", "pc_a40"):
        d = OUT / "train" / cfg / "run"
        if not (d / "metrics.jsonl").exists():
            continue
        ms = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
        info = load_json(d / "info.json")
        loss = {r["step"]: r.get("loss") for r in ms}
        rows = []
        for k in range(1000, 30_001, 1000):
            s = min(k, 29_900)
            win = [loss[x] for x in loss if k - 1000 < x <= k and isinstance(loss[x], float)]
            if s in loss:
                rows.append({"step": k if k in loss else s, "loss": loss[s], "window_mean": sum(win) / len(win)})
        t = {r["step"]: r["time"] for r in ms}
        last = max(t)
        ck = sorted(int(p.name) for p in (PA / "checkpoints" / cfg / "run").iterdir() if p.name.isdigit())
        out[cfg] = {"metrics_path": rel(d / "metrics.jsonl"), "info_path": rel(d / "info.json"),
                    "start_utc": info["start_utc"], "last_logged_step": last,
                    "hours_step0_to_last_log": round((t[last] - t[0]) / 3600, 2),
                    "s_per_step_1000_to_last": round((t[last] - t[1000]) / (last - 1000), 3) if 1000 in t else None,
                    "loss_step0": loss.get(0), "loss_1000": rows, "checkpoints": ck,
                    "peak_bytes_in_use_max": max(m.get("peak_bytes_in_use") or 0 for r in ms for m in r["memory"]),
                    "norm_stats_sha256": info.get("norm_stats_sha256"), "differs_from_base": info.get("differs_from_base")}
    return out


def cmd_numbers(args) -> dict:
    C = {}  # "model/step/instr/key" -> cell numbers
    for c in m3_cells():
        n = cell_numbers(*c)
        if n is not None:
            C["/".join(map(str, c))] = n
    paper = paper_values()
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "paper_values.json").write_text(json.dumps(paper, indent=1, ensure_ascii=False))
    res = {"time_utc": utc(), "host": socket.gethostname(), "pa_version": git("describe", "--tags", "--always", "--dirty"),
           "paper": {**paper, "copy": rel(REPORT / "paper_values.json")}, "cells": C, "groups": {}, "gate": {},
           "vs_paper": {}, "a40_vs_a32": {}, "where": {}, "official": {}, "train": train_numbers()}
    for m in MODELS:
        for s in STEPS:
            sub = {k: C.get(f"{m}/{s}/true/{k}") for k in HELD + TRAIN}
            res["groups"][f"{m}/{s}"] = {"Spatial": group(sub, SPA), "Object": group(sub, OBJ), "held4": group(sub, HELD),
                                         "train4": group(sub, TRAIN)}
        g = res["groups"][f"{m}/{FINAL}"]["train4"]
        if g:
            res["gate"][m] = {"k": g["k"], "n": g["n"], "pass": g["k"] >= 140}
        sub = {k: C.get(f"{m}/{FINAL}/true/{k}") for k in HELD}
        vp = {}
        for k in HELD:
            if sub[k]:
                vp[k] = {"k": sub[k]["k"], "n": 50, "paper_k": paper["successes_of_50"][k], "wilson": sub[k]["wilson"],
                         "result": vs_paper(sub[k]["k"], 50, paper["successes_of_50"][k])}
        for name, keys in (("Object", OBJ), ("Spatial", SPA)):
            if all(sub[k] for k in keys):
                kk = sum(sub[k]["k"] for k in keys)
                pk = sum(paper["successes_of_50"][k] for k in keys)
                vp[name] = {"k": kk, "n": 100, "paper_k": pk, "wilson": wilson(kk, 100), "result": vs_paper(kk, 100, pk)}
        res["vs_paper"][m] = vp
        for key in OBJ:
            w = {i: C[f"{m}/{FINAL}/{i}/{key}"]["where"] for i in ("true", "butter", "empty")
                 if f"{m}/{FINAL}/{i}/{key}" in C and "where" in C[f"{m}/{FINAL}/{i}/{key}"]}
            res["where"][f"{m}/{key}"] = {"by_instruction": {i: {kk: v for kk, v in x.items() if kk != "trials"}
                                                             for i, x in w.items()}, "rule": where_rule(w)}
    for s in STEPS:
        rows = {}
        for k in HELD:
            a, b = C.get(f"a40/{s}/true/{k}"), C.get(f"a32/{s}/true/{k}")
            if a and b:
                rows[k] = paired(a, b)
        if all(k in rows for k in OBJ):
            res["a40_vs_a32"][str(s)] = {"per_task": rows, "Object": combine([rows[k] for k in OBJ]),
                                         "Spatial": combine([rows[k] for k in SPA]) if all(k in rows for k in SPA) else None,
                                         "held4": combine(list(rows.values())) if len(rows) == 4 else None}
    off = official_numbers("a32")
    cmp_rows = {}
    for key, (suite, tid) in TASKS.items():
        ours = C.get(f"a32/{FINAL}/true/{key}")
        o = (off.get(suite) or {}).get("tasks", {}).get(tid)
        if ours and o and o["success"]:
            assert o["task"] == ours["prompt"], (o["task"], ours["prompt"])
            pr = paired({"k": o["k"], "success": o["success"]}, ours)
            pr.update({"official_k": o["k"], "ours_k": ours["k"], "p": mcnemar_exact(pr["n10"], pr["n01"])})
            cmp_rows[key] = pr
    held = {0: [3, 8], 1: [7, 5]}
    res["official"] = {"jobs": {s: {k: v for k, v in d.items() if k != "tasks"} | {
        "tasks": {t: {kk: vv for kk, vv in x.items() if kk != "success"} for t, x in d["tasks"].items()}}
        for s, d in off.items()}, "vs_ours": cmp_rows}
    for i, s in enumerate(SUITES):
        if s in off:
            tr = {t: x for t, x in off[s]["tasks"].items() if t not in held[i]}
            res["official"]["jobs"][s]["train_tasks_k"] = sum(x["k"] for x in tr.values())
            res["official"]["jobs"][s]["train_tasks_n"] = sum(x["n"] for x in tr.values())
            res["official"]["jobs"][s]["held_tasks_k"] = sum(off[s]["tasks"][t]["k"] for t in held[i])
    for name, keys in (("held4", HELD), ("train4", TRAIN), ("Object", OBJ), ("Spatial", SPA)):
        rows = [cmp_rows[k] for k in keys if k in cmp_rows]
        if len(rows) == len(keys):
            res["official"][f"vs_ours_{name}"] = combine(rows)
    for f in ("norm_stats_compare.json", "config_diff.json", "checks.json", "render_check.json"):
        if (REPORT / f).exists():
            res[f.replace(".json", "")] = {"path": rel(REPORT / f), **({} if f == "checks.json" else {})}
    (REPORT / "numbers.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"numbers: {len(C)} cells, groups {len(res['groups'])}, official {list(off)} -> {rel(REPORT / 'numbers.json')}")
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_numbers")
    p.add_argument("cmd", choices=["check", "numbers"])
    args = p.parse_args(argv)
    {"check": cmd_check, "numbers": cmd_numbers}[args.cmd](args)


if __name__ == "__main__":
    main()
