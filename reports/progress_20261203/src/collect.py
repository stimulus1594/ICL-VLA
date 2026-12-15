"""Collect every number of the progress report into numbers.json (with the file each one comes from).

Run from make_report.py; reads only. Times are UTC. Durations after a run ends that nobody has measured yet are marked
"estimate" together with the basis of the estimate.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import pathlib
import re

import common as C

HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}


def runs() -> dict:
    out = {}
    logs = {
        "e71_h": C.LL / "logs/e71/m3/train_e71_h.log",
        "e71_nh": C.LL / "logs/e71/m3/train_e71_nh.log",
        "cappro_l36": C.CP / "logs/m4/train_cappro_l36.log",
        "cappro_l36_nocap": C.CP / "offload/p5wsv/logs/train_cappro_l36_nocap.log",
        "rl_mate_held_shf": C.RL / "logs/train_rl_mate_held_shf.log",
        "rl_mate_held": C.RL / "logs/train_rl_mate_held.log",
        "rl_same": C.RL / "logs/train_rl_same.log",
        "rl_mate_held_shf_s43": C.RL / "logs/train_rl_mate_held_shf_s43.log",
        "rl_cpl_s43": C.RL / "logs/train_rl_cpl_s43.log",
    }
    for k, p in logs.items():
        out[k] = C.tqdm_status(p) if p.exists() else {}
        if out[k] and out[k]["step"] >= out[k]["total"]:  # the last progress line is the final step
            out[k].update({"finished": True, "end_utc": out[k]["time_utc"], "fraction": 1.0})
    # CapPro's own pipeline driver on r5hcz writes "stage NAME: start|done" lines with dates
    stages = {}
    for line in (C.CP / "logs/pipeline.log").read_text().splitlines():
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[[^]]+\] stage (\w+): (start|done)", line)
        if m:
            stages[f"{m.group(2)}:{m.group(3)}"] = m.group(1)
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[[^]]+\] start contextflow\.cappro_nhat run --config cappro_l36_nocap", line)
        if m and "nhat_nocap:run_start" not in stages:
            stages["nhat_nocap:run_start"] = m.group(1)
    out["cappro_l36"]["pipeline_stages"] = stages
    te = C.RL / "logs/train_eval_rl_mate_held.log"
    if te.exists() and out.get("rl_mate_held"):
        for line in te.read_text(errors="replace").splitlines():
            m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) rl_mate_held evaluated", line)
            if m:
                out["rl_mate_held"]["eval_done_utc"] = m.group(1)
    ev_log = C.CP / "offload/p5wsv/logs/eval_nocap_t2.log"
    if ev_log.exists() and out.get("cappro_l36_nocap"):
        for line in ev_log.read_text(errors="replace").splitlines():
            m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[[^]]+\] eval_nocap_t2 waiter done", line)
            if m:
                out["cappro_l36_nocap"]["eval_done_utc"] = m.group(1)
    out["cappro_l36"]["pipeline_log"] = "cappro/logs/pipeline.log"
    if "train_cappro:done" in stages:
        out["cappro_l36"].update({"finished": True, "end_utc": stages["train_cappro:done"], "fraction": 1.0})
    # finished: pi05lora_l36 on d9r42 (metrics.jsonl has a time stamp per record)
    mj = C.CP / "checkpoints/pi05lora_l36/run/metrics.jsonl"
    rec = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    out["pi05lora_l36"] = {"log": C.rel(mj), "step": rec[-1]["step"], "total": 30000, "start_utc": rec[0]["time_utc"],
                           "end_utc": "2026-12-03 12:25:59", "end_source": "cappro/PROGRESS.md (M4/M5 pi05lora_l36)",
                           "fraction": 1.0}
    return out


def diagnosis() -> dict:
    t = C.load(C.RL / "outputs/report/layout_tables.json")["tables"]
    off = C.load(C.CFO / "outputs/report/numbers.json")["agg"]
    runs_ = ("official", "official_run2", "official_run3")
    res = {"source": [C.rel(C.RL / "outputs/report/layout_tables.json"), C.rel(C.CFO / "outputs/report/numbers.json")],
           "held": {}, "train_shift10": {}, "official_runs_none": {}}
    for m in ("replay_open", "cf_a2", "cf_a2_demo_siglip", "vid_a_robot", "b1"):
        res["held"][m] = {p: {"k": t[f"{m}|held|{p}"]["success"], "n": t[f"{m}|held|{p}"]["n"]}
                          for p in ("none", "shift10", "swap")}
    res["held"]["official"] = {p: {"k": sum(off[f"{r}/{p}/held"]["success"] for r in runs_),
                                   "n": sum(off[f"{r}/{p}/held"]["n"] for r in runs_)} for p in ("none", "shift10", "swap")}
    for r in runs_:
        res["official_runs_none"][r] = {"k": off[f"{r}/none/held"]["success"], "n": off[f"{r}/none/held"]["n"]}
    for m in ("cf_a2", "rl_cpl", "rl_dec"):
        res["train_shift10"][m] = {"k": t[f"{m}|train|shift10"]["success"], "n": t[f"{m}|train|shift10"]["n"]}
    return res


def pairing() -> dict:
    """relayout R1: coupled vs decoupled context pairing. Both runs log the same dataset summary (targets, re-arranged
    demos, shares); the pairing rule is in relayout/code/relayout/data.py."""
    import ast
    lt = C.load(C.RL / "outputs/report/layout_tables.json")
    t, pr = lt["tables"], lt["paired"]
    res = {"source": [C.rel(C.RL / "outputs/report/layout_tables.json"), "relayout/code/relayout/data.py（配对规则）",
                      "relayout/logs/train_rl_cpl.log、train_rl_dec.log（relayout dataset 一行）",
                      "relayout/data/relayout_v1/task_*/plan.json（摆放种类）"]}
    ds = {}
    for m in ("rl_cpl", "rl_dec"):
        for line in (C.RL / f"logs/train_{m}.log").open(errors="replace"):
            if "relayout dataset:" in line:
                s = line.split("relayout dataset:", 1)[1]
                ds[m] = ast.literal_eval(s[:s.rindex("}") + 1].strip())
                break
    a, b = ds["rl_cpl"], ds["rl_dec"]
    modes = a["relayout_modes"]
    res["data"] = {"pairing": {m: v["pairing"] for m, v in ds.items()},
                   "same_apart_from_pairing": all(a[k] == b[k] for k in a if k != "pairing"),
                   "relayout_share": a["relayout_share"], "native_context": a["native_context"],
                   "native_tasks": a["native_tasks"], "native_episodes": a["native_episodes"],
                   "relayout_tasks": len(modes), "relayout_episodes": a["relayout_episodes"],
                   "modes_per_task": [min(len(v) for v in modes.values()), max(len(v) for v in modes.values())]}
    kinds, swap_suites = {}, set()
    for p in sorted((C.RL / "data/relayout_v1").glob("task_*/plan.json")):
        plan = C.load(p)
        for mm in plan["modes"]:
            kinds.setdefault(mm["kind"], set())
            if mm.get("distance") is not None:
                kinds[mm["kind"]].add(round(100 * mm["distance"]))
            if mm["kind"] == "swap":
                swap_suites.add(plan["suite"])
    res["mode_kinds_cm"] = {k: sorted(v) for k, v in kinds.items()}
    res["swap_suites"] = sorted(swap_suites)
    res["train"] = {}
    for m in ("cf_a2", "rl_cpl", "rl_dec"):
        none, s10 = t[f"{m}|train|none"], t[f"{m}|train|shift10"]
        res["train"][m] = {"none": {"k": none["success"], "n": none["n"]}, "shift10": {"k": s10["success"], "n": s10["n"]},
                           "lost_old": s10["lost_old"], "none_success": s10["none_success"],
                           "per_task_shift10": s10["per_task"]}
    res["paired_shift10"] = {k: pr[f"{k}|train|shift10"] for k in ("cf_a2|rl_cpl", "rl_cpl|rl_dec")}
    return res


def _cell(root: pathlib.Path, model: str, perturb: str, suite: str, tid: int) -> dict | None:
    f = root / model / perturb / suite / f"task_{tid:02d}.json"
    lay = f.with_name(f"task_{tid:02d}.layout.json")
    if not f.exists():
        return None
    d = C.load(f)
    out = {"k": d["num_success"], "n": d["num_trials"], "file": C.rel(f)}
    if lay.exists():
        L = C.load(lay)
        on_t = near_new = closed = 0
        for tr in L["trials"]:
            fc = tr.get("first_close")
            if not fc:
                continue
            closed += 1
            on_t += fc.get("nearest_object_now") == tr.get("target")
            if fc.get("dist_target_new") is not None and fc.get("dist_target_old") is not None:
                near_new += fc["dist_target_new"] < fc["dist_target_old"]
        out.update({"first_grasp_on_target": on_t, "first_close_near_new": near_new, "closed": closed})
    return out


def heldout() -> dict:
    """Relayout's held-out Object tasks without instruction (the demonstration is the only task specification)."""
    ev, nv = C.RL / "outputs/eval", C.RL / "outputs/eval_novel"
    models = ["cf_a2_np", "rl_dec_np", "rl_app8_np", "rl_same_np", "rl_mate_held_shf_np_10000", "rl_mate_held_shf_np"]
    tests = {"O1": (ev, "libero_object", 7), "O2": (ev, "libero_object", 5), "N1": (nv, "libero_novel", 1),
             "N2": (nv, "libero_novel", 2), "N3": (nv, "libero_novel", 3)}
    res = {"source": ["relayout/outputs/eval/<model>/<perturb>/libero_object/task_XX.json (+ .layout.json)",
                      "relayout/outputs/eval_novel/<model>/<perturb>/libero_novel/task_XX.json (+ .layout.json)",
                      "relayout/outputs/report/layout_tables.json",
                      "relayout/PROGRESS.md 2026-12-03 12:26, 13:30, 19:30:35, 20:00:37"],
           "none": {}, "perturbed": {}}
    for m in models:
        res["none"][m] = {k: _cell(root, m, "none", s, i) for k, (root, s, i) in tests.items()}
    for m in ("rl_mate_held_shf_np_10000", "rl_mate_held_shf_np", "cf_a2_np"):
        res["perturbed"][m] = {f"{k}/{p}": _cell(tests[k][0], m, p, tests[k][1], tests[k][2])
                               for k in ("O1", "O2", "N1", "N2", "N3") for p in ("none", "shift10", "swap")}
    # the 4 held-out tasks (S1, S2, O1, O2) and the 2 Object training tasks, with instruction, from relayout's tables
    t = C.load(C.RL / "outputs/report/layout_tables.json")["tables"]
    res["layout"] = {}
    for m in ("cf_a2", "rl_dec", "rl_same", "rl_mate_held_shf", "rl_mate_held_shf_np", "rl_mate_held", "rl_mate_held_np"):
        row = {}
        for g in ("held", "train"):
            for p in ("none", "shift10", "swap"):
                v = t.get(f"{m}|{g}|{p}")
                if v:
                    row[f"{g}/{p}"] = {"k": v["success"], "n": v["n"], "per_task": v.get("per_task")}
        if row:
            res["layout"][m] = row
    nt = C.load(C.RL / "outputs/report/novel_tables.json")["tables"]
    res["novel"] = {m: {p: {"k": nt[f"{m}|all|{p}"]["success"], "n": nt[f"{m}|all|{p}"]["n"]}
                        for p in ("none", "shift10", "swap") if f"{m}|all|{p}" in nt}
                    for m in ("cf_a2", "rl_mate_held_shf", "rl_mate_held_shf_np", "rl_mate_held")}
    # scene-shuffle ablation: rl_mate_held_shf (shuffled scenes) vs rl_mate_held (same data without them), paired McNemar
    lp = C.load(C.RL / "outputs/report/layout_tables.json")["paired"]
    npr = C.load(C.RL / "outputs/report/novel_tables.json").get("paired", {})
    res["shf_vs_noshf"] = {}
    for g, src in (("held", lp), ("train", lp), ("all", npr)):
        for pt in ("none", "shift10", "swap"):
            v = src.get(f"rl_mate_held_shf|rl_mate_held|{g}|{pt}")
            if v:
                res["shf_vs_noshf"][f"{g}/{pt}"] = v
    return res


def _trials(f: pathlib.Path) -> dict | None:
    if not f.exists():
        return None
    d = C.load(f)
    return {"k": d["num_success"], "n": d["num_trials"], "by_init": {t["init_state"]: bool(t["success"]) for t in d["trials"]}}


def mcnemar(a: dict, b: dict) -> dict:
    """Exact two-sided McNemar test on paired outcomes (same task and init state)."""
    from math import comb

    only_a = sum(v and not b[k] for k, v in a.items() if k in b)
    only_b = sum(b[k] and not v for k, v in a.items() if k in b)
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n)
    return {"only_a": only_a, "only_b": only_b, "p": p}


def cappro() -> dict:
    res = {"source": ["cappro/outputs/eval/<model>/<step>/{held,train}/<condition>/<suite>/task_XX.json",
                      "cappro/checkpoints/<model>/run/metrics.jsonl", "cappro/outputs/report/nhat.json",
                      "cappro/PROGRESS.md（M5、M6）"], "eval": {}, "loss": {}, "cond": {}, "tests": {}}
    paired = {}
    for m in ("b0", "pi05lora_l36"):
        row = {}
        for grp, tasks in (("held", HELD), ("train", TRAIN)):
            for name, (suite, tid) in tasks.items():
                c = _trials(C.CP / f"outputs/eval/{m}/29999/{grp}/p1/{suite}/task_{tid:02d}.json")
                if c:
                    row[name] = {"k": c["k"], "n": c["n"]}
                    paired.setdefault(f"{m}/p1", {}).update({(name, i): s for i, s in c["by_init"].items()})
        res["eval"][m] = row
    # CapPro: one directory per condition (h1 own video + instruction, h2 masked video, h3 paired task's video,
    # h4-h6 the same without instruction, h7 other demos without instruction); 10000 and 20000 have h1, h3
    # cappro_l36_nocap (T2, caption loss removed): 29999 with h1-h3 on the held-out tasks and h1 on the training tasks
    res["cond_nocap"] = {}
    for model, steps, key in (("cappro_l36", ("29999", "20000", "10000"), "cond"), ("cappro_l36_nocap", ("29999",), "cond_nocap")):
        for step in steps:
            for grp, tasks in (("held", HELD), ("train", TRAIN)):
                base = C.CP / f"outputs/eval/{model}/{step}/{grp}"
                if not base.exists():
                    continue
                for cond_dir in sorted(base.iterdir()):
                    row = {}
                    for name, (suite, tid) in tasks.items():
                        c = _trials(cond_dir / suite / f"task_{tid:02d}.json")
                        if c:
                            row[name] = {"k": c["k"], "n": c["n"]}
                            paired.setdefault(f"{model}_{step}/{grp}/{cond_dir.name}", {}).update(
                                {(name, i): s for i, s in c["by_init"].items()})
                    if row:
                        res[key][f"{step}/{grp}/{cond_dir.name}"] = row
    res["eval"]["cappro_l36_nocap"] = dict(res["cond_nocap"].get("29999/held/h1", {}))
    res["eval"]["cappro_l36_nocap"].update(res["cond_nocap"].get("29999/train/h1", {}))
    res["eval"]["cappro_l36"] = {k: v for k, v in res["cond"].get("29999/held/h1", {}).items()}
    res["eval"]["cappro_l36"].update(res["cond"].get("29999/train/h1", {}))
    pairs = [("h1 对 LoRA", "cappro_l36_29999/held/h1", "pi05lora_l36/p1"), ("h1 对 B0", "cappro_l36_29999/held/h1", "b0/p1"),
             ("h1（本任务视频）对 h3（配对任务视频）", "cappro_l36_29999/held/h1", "cappro_l36_29999/held/h3"),
             ("h1 对 h2（屏蔽视频）", "cappro_l36_29999/held/h1", "cappro_l36_29999/held/h2"),
             ("h4 对 h5（不给指令）", "cappro_l36_29999/held/h4", "cappro_l36_29999/held/h5"),
             ("nocap h1 对 h3", "cappro_l36_nocap_29999/held/h1", "cappro_l36_nocap_29999/held/h3"),
             ("nocap h1 对 h2", "cappro_l36_nocap_29999/held/h1", "cappro_l36_nocap_29999/held/h2"),
             ("CapPro h1 对 nocap h1", "cappro_l36_29999/held/h1", "cappro_l36_nocap_29999/held/h1")]
    for lab, a, b in pairs:
        if a in paired and b in paired:
            held_keys = {k: v for k, v in paired[a].items() if k[0] in HELD}
            res["tests"][lab] = {"a": sum(held_keys.values()), "b": sum(v for k, v in paired[b].items() if k[0] in HELD),
                                 **mcnemar(held_keys, paired[b])}
    for m in ("cappro_l36", "cappro_l36_nocap", "pi05lora_l36"):
        f = C.CP / f"checkpoints/{m}/run/metrics.jsonl"
        res["loss"][m] = C.jsonl_metric(f, "action_loss")
    nh = C.CP / "outputs/report/nhat.json"
    if nh.exists():
        n = C.load(nh)["cappro"]
        # keys are <model>_<step>; keep the two models apart (cappro_l36_10000 and cappro_l36_nocap_10000 share the step)
        res["nhat"], res["nhat_nocap"] = {}, {}
        for k, v in n.items():
            model, step = k.rsplit("_", 1)
            dst = {"cappro_l36": res["nhat"], "cappro_l36_nocap": res["nhat_nocap"]}.get(model)
            if dst is not None:
                dst[step] = {"N_swap": [1e3 * x for x in v["instr"]["N_swap"]],
                             "N_none": [1e3 * x for x in v["instr"]["N_none"]]}
    return res


def toy() -> dict:
    out = {"source": "relayout/toy/runs/dl*_fixmix0.4_s{0,1}_10k.json (evals[-1], held_tasks/*)", "q": {}}
    for q in ("0", "0.2", "0.5", "1.0"):
        rows = []
        for s in (0, 1):
            f = C.RL / f"toy/runs/dlq{q}_fixmix0.4_s{s}_10k.json"
            if f.exists():
                ev = C.load(f)["evals"][-1]
                rows.append({p: ev[f"held_tasks/{p}"]["success"] for p in ("none", "shift", "swap")})
        out["q"][q] = rows
    return out


def latent() -> dict:
    n = C.load(C.LL / "outputs/report/numbers.json")
    e = n["e04"]["pooled"]
    l2 = n["e50_l2"]
    res = {"source": C.rel(C.LL / "outputs/report/numbers.json")}
    keep = ("cumulative", "cumulative_counts", "cumulative_bootstrap_ci95", "beta_mle", "beta_cumulative",
            "homogeneous_cumulative", "mean_p", "scene_classes", "per_attempt", "history_headroom")
    res["e04_l90"] = {k: e["libero_90"][k] for k in keep}
    res["e04_l90"]["conditional"] = [{k: c[k] for k in ("k", "successes", "at_risk", "rate")} for c in e["libero_90"]["conditional"]]
    res["e04_held"] = {k: e["held_out"][k] for k in ("cumulative", "scene_classes")}
    res["robotwin"] = {k: n["robotwin"]["pooled"][k] for k in ("cumulative", "scene_classes")}
    res["l2_pooled"] = {t: {"k": v["k"], "n": v["n"]} for t, v in l2["pooled"].items()}
    res["l2_tasks"] = {name: {t: {"k": c["k"], "n": c["n"]} for t, c in v["curve"].items()} for name, v in l2["tasks"].items()}
    res["l2_compensated"] = {t: {"k": v["k"], "n": v["n"]} for t, v in l2["pooled_compensated"].items()}
    res["l2_cross"] = {"50": l2["pooled_cross_50"], "30": l2["pooled_cross_30"]}
    res["l1_expert"] = {g: {c: {"k": v["k"], "n": v["n"]} for c, v in n["e50_l1_expert"][g]["candidates"].items()}
                        for g in n["e50_l1_expert"]}
    res["l1_empty"] = {g: n["e50_l1_empty"][g]["selected_counts"] for g in n["e50_l1_empty"]}
    return res


def e71() -> dict:
    chk = C.load(C.LL / "outputs/report/e71_data_check.json")
    s0 = C.load(C.LL / "outputs/report/e71_step0.json")
    res = {"source": [C.rel(C.LL / "outputs/report/e71_data_check.json"), C.rel(C.LL / "outputs/report/e71_step0.json"),
                      "libero_latent/logs/e71/m3/train_e71_{h,nh}.log", "libero_latent/PROGRESS.md (E7.1 M2, M3)"]}
    res["replay"] = {k: chk["replay"][k] for k in ("attempts", "ok", "scene_ok", "state_ok", "eef_ok", "max_state_diff")}
    res["counts"] = chk["data_counts"]
    res["by_split"] = {s: {k: v[k] for k in ("scenes", "classes", "targets", "target_frames", "contexts", "targets_in_mixed",
                                             "contexts_in_mixed")} for s, v in chk["by_split"].items()}
    res["size_GB"] = chk["size"]["total_GB"]
    res["step0"] = {"loss_b0": s0["loss_b0_mean"], "loss_e71": s0["loss_e71_mean"], "ok": s0["ok"],
                    "e71_vs_b0": s0["e71_vs_b0_all"], "control": s0["control_e71_with_context_vs_b0"]}
    res["policycheck"] = {"queries_bit_identical": [47, 80], "source": "libero_latent/outputs/report/e71_policy_check_*.json"}
    for k in ("t06_i00_a2", "t49_i00_a3"):
        f = C.LL / f"outputs/report/e71_policy_check_{k}.json"
        if f.exists():
            res.setdefault("policycheck_files", []).append(C.rel(f))
    res["loss"] = {m: C.step_metrics(C.LL / f"logs/e71/m3/train_e71_{m}.log", "loss") for m in ("h", "nh")}
    res["sample_mix"] = {"history": 159946, "e04": 63698, "libero4": 96356,
                         "source": "libero_latent/logs/e71/m3/train_e71_h.log ('e71 sample types over all 320000 indices')"}
    return res


def e51() -> dict:
    ll = C.E51 / "ll"
    prog = C.E51 / "PROGRESS.md"
    out = {"clone_exists": ll.exists(), "progress_exists": prog.exists(), "source": [C.rel(C.E51 / "GOAL.md")]}
    if ll.exists():  # .git/description is written once by git clone and never touched again
        t = (ll / ".git/description").stat().st_mtime
        out["clone_time_utc"] = dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    if prog.exists():
        text = prog.read_text()
        out["source"].append(C.rel(prog))
        secs = []
        for part in text.split("\n## ")[1:]:
            head = part.split("\n", 1)[0].strip()
            secs.append({"heading": head, "name": head.split("（")[0].strip(), "passed": "结论：通过" in part})
        out["sections"] = secs
    res_files = sorted(glob.glob(str(ll / "outputs/eval/e51*/**/task_*.json"), recursive=True))
    out["result_files"] = len(res_files)
    rep = ll / "outputs/report"
    if (rep / "e51_theta.json").exists():
        th = C.load(rep / "e51_theta.json")
        out["theta"] = {"train": th["train_thetas"], "test": th["test_thetas"], "a": th["a_deg"], "b": th["b_deg"],
                        "pooled": {t: {"k": v["successes"], "n": v["n"]} for t, v in th["pooled"].items()}}
        out["source"].append(C.rel(rep / "e51_theta.json"))
    if (rep / "e51_counts.json").exists():
        co = C.load(rep / "e51_counts.json")
        tr = co["l1"]["train"]
        out["l1_train"] = {g: {h: {k: v[k] for k in ("scenes", "with_both", "target_attempts", "failure_attempts")}
                               for h, v in hs.items()} for g, hs in tr.items()}
        out["l2_train"] = {a: {k: v["pooled"][k] for k in ("scenes", "with_target", "with_both", "target_attempts",
                                                          "failure_attempts")} for a, v in co["l2"]["train"].items()}
        sb = co.get("states_bytes")
        out["states_MB"] = round((sb.get("total") if isinstance(sb, dict) else sb) / 1e6, 1) if sb else None
        out["attempts"] = co.get("attempts")
        out["source"].append(C.rel(rep / "e51_counts.json"))
    if (rep / "e51_checks.json").exists():
        out["checks_ok"] = C.load(rep / "e51_checks.json").get("ok")
        out["source"].append(C.rel(rep / "e51_checks.json"))
    # first-attempt success of the uncompensated B0 and success of the compensated expert per training angle
    rates = {}
    for a in out.get("theta", {}).get("train", []):
        b0 = [C.load(f) for f in glob.glob(str(ll / f"outputs/eval/e51_l2/l2_t{a}/*/task_*.json"))]
        ex = [C.load(f) for f in glob.glob(str(ll / f"outputs/eval/e51_l2/l2_t{a}c/*/task_*.json"))]
        if b0 and ex:
            rates[str(a)] = {"b0_first": {"k": sum(d["num_success_by_attempt"][0] for d in b0),
                                          "n": sum(d["num_trials"] for d in b0)},
                             "expert_all": {"k": sum(sum(d["num_success_by_attempt"]) for d in ex),
                                            "n": sum(d["num_trials"] * d["attempts"] for d in ex)}}
    out["rates"] = rates
    l1x = {}
    for f in glob.glob(str(ll / "outputs/eval/e51_l1/*/libero_goal/task_*.json")):
        d = C.load(f)
        cell = pathlib.Path(f).parent.parent.name
        l1x[cell] = {"k": sum(d["num_success_by_attempt"]), "n": d["num_trials"] * d["attempts"]}
    out["l1_expert"] = l1x
    if prog.exists():
        m = re.search(r"## 收尾（(\d\d:\d\d)", prog.read_text())
        out["done_utc"] = f"2026-12-03 {m.group(1)}:00" if m else None
    return out


def critic() -> dict:
    m = C.load(C.CRITIC / "outputs/eval/metrics.json")["methods"]
    g = lambda meth, split, key: m[meth][split][key]["value"]  # noqa: E731
    rows = [("见过的任务：子目标边界 F1（±10 步）", "seen", "boundary_f1@10", 0.8),
            ("见过的任务：成败 AUC", "seen", "auc_final_progress", 0.85),
            ("见过的任务：分叉排序", "seen", "fork_rank", 0.8),
            ("没见过的任务：子目标边界 F1（±10 步）", "unseen", "boundary_f1@10", 0.7),
            ("没见过的任务：成败 AUC", "unseen", "auc_final_progress", 0.8)]
    out = {"source": [C.rel(C.CRITIC / "outputs/eval/metrics.json"), "critic/outputs/report/REPORT.md（验收标准表）"],
           "rows": []}
    for label, split, key, thr in rows:
        base = m["siglip_cos"][split].get(key, {}).get("value") if key in m["siglip_cos"][split] else None
        out["rows"].append({"label": label, "value": g("critic", split, key), "threshold": thr, "siglip_cos": base})
    return out


def subtasks() -> dict:
    n = C.load(C.SUBTASK_REPORT / "numbers.json")
    st = n["stats"]
    chk = C.load(C.SUBTASK_REPORT / "cache/grasp_rule_check.json")["carry_failures_vs_known_issues"]
    cases = C.load(C.SUBTASK_REPORT / "cache/grasp_rule_cases.json")["counts"]
    known = chk["gripper command open at the boundary"]["false_grasp"] + chk["object does not move while the gripper is closed"]["false_grasp"]
    return {"source": [C.rel(C.SUBTASK_REPORT / "numbers.json"), C.rel(C.SUBTASK_REPORT / "cache/grasp_rule_check.json"),
                       C.rel(C.SUBTASK_REPORT / "cache/grasp_rule_cases.json")],
            "tasks": st.get("tasks"), "demos": st.get("demos"), "false_grasps_in_report": n["issues"]["false_grasp"],
            "false_grasps_after_check": known + cases["false grasp after release"]}


def events(r: dict, e51_done: str | None = None) -> list[dict]:
    """Gantt segments per machine. Measured times come from the progress files and logs named in `source`; segments
    after a run that nobody has timed yet are estimates (`estimate` gives the basis)."""
    def ts(s):
        return dt.datetime.fromisoformat(s if len(s) > 8 else f"2026-12-03 {s}")

    def plus(s, hours):
        return (ts(s) + dt.timedelta(hours=hours)).isoformat(sep=" ")

    ev = []

    def add(machine, label, start, end, status, source, estimate=None):
        ev.append({"machine": machine, "label": label, "start": ts(start).isoformat(sep=" "),
                   "end": ts(end).isoformat(sep=" "), "status": status, "source": source, "estimate": estimate})

    PL, PC = "libero_latent/PROGRESS.md", "cappro/PROGRESS.md"
    now = C.utc_now().isoformat(sep=" ")
    h, nh = r["e71_h"], r["e71_nh"]
    end71 = max(h.get("end_utc") or h["eta_utc"], nh.get("end_utc") or nh["eta_utc"])
    add("psnzm", "M0–M1 代码和测试", "09:30:00", "12:50:00", "done", f"{PL}（E7.1 M0、M1）")
    add("psnzm", "等 GPU 6 的回复", "12:50:00", "16:51:00", "wait", f"{PL}（用户决定：GPU 6 不做渲染）")
    add("psnzm", "M2 数据", "16:52:00", "17:17:00", "done", f"{PL}（M2 数据）")
    add("psnzm", "M3 训练 H 和 NH", h["start_utc"], end71, "done" if h.get("finished") and nh.get("finished") else "run",
        "libero_latent/logs/e71/m3/train_e71_{h,nh}.log")
    done71 = bool(h.get("finished") and nh.get("finished"))
    add("psnzm", "M4–M6 探针、评测、报告" if done71 else "M4–M6（估计）", end71, plus(end71, 3), "run" if done71 else "plan",
        "libero_latent/logs/e71/m4/（探针日志）" if done71 else "libero_latent/GOAL_e71.md 第 5 节",
        "结束时间按评测 30 个格子约 1–1.5 h、探针和报告约 1.5 h 估计")
    lora = r["pi05lora_l36"]
    add("d9r42", "pi05lora_l36 训练", lora["start_utc"], lora["end_utc"], "done", lora["end_source"])
    add("d9r42", "评测", "12:26:41", "12:49:31", "done", f"{PC}（M4/M5 pi05lora_l36）")
    add("d9r42", "空闲", "12:49:31", "17:30:00", "idle", "latent_e51/ll 的克隆时间")
    e51_end = e51_done or "2026-12-03 22:00:00"
    add("d9r42", "E5.1 数据", "17:30:00", e51_end, "done" if e51_done else "run", "latent_e51/PROGRESS.md")
    if e51_done:
        add("d9r42", "空闲，待你决定下一步", e51_end, now, "decide", "latent_e51/PROGRESS.md（收尾）之后没有新任务")
    cp = r["cappro_l36"]
    st = cp.get("pipeline_stages", {})
    add("r5hcz", "cappro_l36 训练", cp["start_utc"], cp.get("end_utc") or cp["eta_utc"],
        "done" if cp.get("finished") else "run", cp.get("pipeline_log", cp["log"]))
    # short labels: each evaluation bar is only ~1.1 h wide, a longer label runs into the next bar
    for stage, lab in (("eval_cappro_t1", "T1"), ("eval_cappro_t2", "T2"), ("nhat_cappro", "N̂")):
        s0, s1 = st.get(f"{stage}:start"), st.get(f"{stage}:done")
        if s0:
            add("r5hcz", lab, s0, s1 or plus(s0, 1.0), "done" if s1 else "run", cp["pipeline_log"])
    nc = r["cappro_l36_nocap"]
    nc_end = nc.get("end_utc") or nc["eta_utc"]
    if st.get("nhat_nocap:start"):
        run0 = st.get("nhat_nocap:run_start") or nc_end
        add("r5hcz", "等 nocap 的检查点", st["nhat_nocap:start"], run0, "wait", cp["pipeline_log"])
        if st.get("nhat_nocap:done"):
            add("r5hcz", "nocap 的 N̂", run0, st["nhat_nocap:done"], "done", cp["pipeline_log"])
            add("r5hcz", "空闲，待你决定", st["nhat_nocap:done"], now, "decide", f"{cp['pipeline_log']}（pipeline finished）")
        elif st.get("nhat_nocap:run_start"):
            add("r5hcz", "nocap 的 N̂", st["nhat_nocap:run_start"], plus(st["nhat_nocap:run_start"], 0.6), "run",
                cp["pipeline_log"], "结束时间按 cappro_l36 的 N̂ 约 32 分钟估计")
        else:
            add("r5hcz", "nocap 的 N̂（估计）", nc_end, plus(nc_end, 0.6), "plan", cp["pipeline_log"],
                "cappro_l36 的 N̂ 用了约 32 分钟")
    add("p5wsv", "cappro_l36_nocap 训练", nc["start_utc"], nc_end, "done" if nc.get("finished") else "run", nc["log"])
    if nc.get("eval_done_utc"):
        add("p5wsv", "评测", nc_end, nc["eval_done_utc"], "done", "cappro/offload/p5wsv/logs/eval_nocap_t2.log")
        add("p5wsv", "空闲，待你决定", nc["eval_done_utc"], now, "decide",
            "cappro/offload/p5wsv/logs/eval_nocap_t2.log（waiter done）之后没有新任务")
    else:
        add("p5wsv", "评测" if nc.get("finished") else "评测（估计）", nc_end, plus(nc_end, 1.5),
            "run" if nc.get("finished") else "plan",
            "cappro/offload/p5wsv/logs/eval_nocap_t2.log" if nc.get("finished") else "cappro/offload/p5wsv/eval_nocap_t2.sh",
            "留出 h1、h2、h3 和训练任务 h1，结束时间按 1.5 h 估计")
    sh = r["rl_mate_held_shf"]
    add("xl5lq 卡 0–3", "rl_mate_held_shf 训练", sh["start_utc"], sh.get("end_utc") or sh["eta_utc"], "done", sh["log"])
    add("xl5lq 卡 0–3", "评测", "17:59:00", "2026-12-03 19:30:35", "done", "relayout/PROGRESS.md 2026-12-03 19:30:35")
    s43 = r.get("rl_mate_held_shf_s43") or {}
    if s43.get("start_utc"):
        add("xl5lq 卡 0–3", f"种子 43 训练（{s43['start_utc'][11:16]} 按规则自动开始）", s43["start_utc"],
            s43.get("end_utc") or s43["eta_utc"],
            "done" if s43.get("finished") else "run", s43["log"])
        add("xl5lq 卡 0–3", "评测（估计）", s43.get("end_utc") or s43["eta_utc"], plus(s43.get("end_utc") or s43["eta_utc"], 2),
            "plan", "relayout/logs/rl_shape_eval_later.sh", "按 rl_mate_held_shf 的评测和探针约 2 h 估计")
    rs = r.get("rl_same") or {}
    if rs.get("start_utc"):
        add("xl5lq 卡 4–7", "rl_same 训练", rs["start_utc"], "10:19:00", "done", rs["log"])
    add("xl5lq 卡 4–7", "评测", "10:19:00", "11:59:40", "done", "relayout/PROGRESS.md 2026-12-03 11:59:40")
    mh = r["rl_mate_held"]
    mh_end = mh.get("end_utc") or mh["eta_utc"]
    add("xl5lq 卡 4–7", "rl_mate_held 训练", mh["start_utc"], mh_end, "done" if mh.get("finished") else "run", mh["log"])
    cs = r.get("rl_cpl_s43") or {}
    if mh.get("eval_done_utc"):
        add("xl5lq 卡 4–7", "评测", "2026-12-04 00:15:32", mh["eval_done_utc"], "done", "relayout/logs/train_eval_rl_mate_held.log")
        if cs.get("start_utc"):
            cs_end = cs.get("end_utc") or cs["eta_utc"]
            add("xl5lq 卡 4–7", "rl_cpl 种子 43 训练", cs["start_utc"], cs_end, "done" if cs.get("finished") else "run", cs["log"])
            add("xl5lq 卡 4–7", "评测（估计）", cs_end, plus(cs_end, 1), "plan", "relayout/PLAN.md（rl_cpl 种子 43 评测后的排程）",
                "第一个种子的 22 个格子在 12-02 约 08:16–08:51 评测完（relayout/PROGRESS.md），按 1 h 估计")
    elif mh.get("finished"):
        add("xl5lq 卡 4–7", "评测（估计）", "2026-12-04 00:15:32", "2026-12-04 02:15:32", "run",
            "relayout/logs/train_eval_rl_mate_held.log（00:15:32 开始 44 个格子）", "按 rl_mate_held_shf 的评测约 1.5–2 h 估计")
        add("xl5lq 卡 4–7", "之后：rl_cpl 种子 43", "2026-12-04 02:45:00", "2026-12-04 13:00:00", "plan",
            "relayout/logs/after_rl_same_next.sh", "relayout 训练 20k 步约 10–11 h")
    else:
        add("xl5lq 卡 4–7", "评测（估计）", mh_end, plus(mh_end, 2), "plan", "relayout/logs/after_rl_same_next.sh",
            "按 rl_same 的评测时间估计")
    return ev


GATES = [("G1", "2026-12-06", "critic 验收；LIBERO-Latent 专家成功率；E0.4 提升空间"),
         ("G2", "2026-12-13", "E5.1：L1 上 H 比 R 的 4 次累计高 ≥ 15 个点"),
         ("G3", "2026-12-20", "E3.1 / E2.1：人手示范 c1 − c3 ≥ 15 个点"),
         ("G4", "2027-01-03", "E7.1、E8：主表定型"),
         ("摘要", "2027-01-14", "ICML 2027 摘要截止"),
         ("全文", "2027-01-22", "ICML 2027 全文截止（AoE）")]


def main() -> dict:
    now = C.utc_now()
    r = runs()
    e51_ = e51()
    nums = {"generated_at_utc": now.isoformat(sep=" "), "runs": r, "events": events(r, e51_.get("done_utc")), "diagnosis": diagnosis(), "pairing": pairing(),
            "relayout_progress_mtime_utc": dt.datetime.fromtimestamp((C.RL / "PROGRESS.md").stat().st_mtime,
                                                                     dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "heldout": heldout(),
            "toy": toy(), "cappro": cappro(), "latent": latent(), "e71": e71(), "e51": e51_, "critic": critic(),
            "subtasks": subtasks(), "gates": [{"name": a, "date": b, "what": c} for a, b, c in GATES],
            "gates_source": "embodied_icl/ICML2027_PLAN.md 第 10 节（决策点表）"}
    (C.HERE / "numbers.json").write_text(json.dumps(nums, ensure_ascii=False, indent=1))
    return nums


if __name__ == "__main__":
    n = main()
    for k, v in n["runs"].items():
        print(k, v.get("step"), v.get("total"), v.get("s_per_step"), v.get("start_utc"), v.get("eta_utc", v.get("end_utc")))
