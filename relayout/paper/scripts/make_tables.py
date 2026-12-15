"""LaTeX tables of the paper, computed from the result files (every number in generated/*.tex comes from here).

  source relayout/env.sh; python paper/scripts/make_tables.py
Inputs (all read only):
  relayout/outputs/report/layout_tables.json   (python -m relayout.report; LIBERO layout perturbations, all models)
  relayout/outputs/report/replayability.json   (python -m relayout.replayability)
  relayout/toy/runs/sweep_*.json               (toy/toy_icl.py)
  relayout/data/relayout_v1/task_*/{plan,mode_*/summary}.json  (relayout.gen)
  demo_swap/outputs/report/numbers.json        (component swaps)
"""

from __future__ import annotations

import collections
import json
import pathlib
import statistics

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
RL = ZW / "relayout"
OUT = RL / "paper" / "generated"
NUM = {}  # every number written, also saved to generated/numbers.json


def put(key, value):
    NUM[key] = value
    return value


def mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p for b and c discordant pairs."""
    from math import comb

    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def toy_table() -> str:
    runs = {}
    files = sorted((RL / "toy" / "runs").glob("sweep_*.json")) + sorted((RL / "toy" / "runs").glob("fixmix0.4_*.json"))
    for f in files:
        d = json.loads(f.read_text())
        if "evals" not in d or d["evals"][-1]["step"] != d["args"]["steps"]:
            continue
        a = d["args"]
        last = d["evals"][-1]
        runs.setdefault((a["features"], a["p_dec"]), []).append((a["seed"], last))
    rows = []
    feats = [("learned", "learned"), ("fixed", "fixed random"), ("episodic", "per-episode random"),
             ("fixmix", "fixed, 40\\% re-drawn")]
    conds = [("train_tasks", "none"), ("train_tasks", "shift"), ("train_tasks", "swap"),
             ("held_tasks", "none"), ("held_tasks", "shift"), ("held_tasks", "swap")]
    for fk, fname in feats:
        first = True
        for p in (0.0, 0.5, 1.0):
            rs = runs.get((fk, p))
            if not rs:
                continue
            cells = []
            for split, cond in conds:
                v = [100 * ev[f"{split}/{cond}"]["success"] for _, ev in rs]
                put(f"toy/{fk}/p{p}/{split}/{cond}/success_mean", statistics.mean(v))
                put(f"toy/{fk}/p{p}/{split}/{cond}/success_seeds", v)
                cells.append(f"{statistics.mean(v):.0f}" + ("" if max(v) - min(v) < 10 else f"$^{{\\pm}}$"))
            old = [100 * ev["held_tasks/shift"]["nearer_old"] for _, ev in rs]
            put(f"toy/{fk}/p{p}/held_tasks/shift/nearer_old_mean", statistics.mean(old))
            label = fname if first else ""
            first = False
            rows.append(f"{label} & {p:g} & " + " & ".join(cells) + f" & {statistics.mean(old):.0f} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    steps = sorted({ev['step'] for rs in runs.values() for _, ev in rs})
    put("toy/steps", steps)
    put("toy/n_seeds", sorted({len(v) for v in runs.values()}))
    return "\n".join(rows) + "\n"


def gen_stats() -> str:
    root = RL / "data" / "relayout_v1"
    rows = []
    tot = collections.Counter()
    for tdir in sorted(root.glob("task_*")):
        plan = json.loads((tdir / "plan.json").read_text())
        n_nat = sum(s["native_success"] for s in plan["sources"])
        parts = []
        for m in plan["modes"]:
            s = json.loads((tdir / f"mode_{m['mode']:02d}" / "summary.json").read_text())
            lab = {"shift": "sh", "place": "pl", "swap": "sw"}[m["kind"]]
            if m["kind"] == "swap":
                lab += "(" + m["partner"].replace("_1", "").replace("_", " ") + ")"
            else:
                lab += f"{100 * m['distance']:.0f}"
            parts.append(f"{lab} {s['num_success']}/{s['num_sources']}")
            tot["ok"] += s["num_success"]
            tot["tried"] += s["num_sources"]
            tot[m["kind"] + "_ok"] += s["num_success"]
            tot[m["kind"] + "_tried"] += s["num_sources"]
        put(f"gen/{tdir.name}/native_ok", n_nat)
        put(f"gen/{tdir.name}/n_candidates", len(plan["candidates"]))
        rows.append(f"{tdir.name[5:]} & {plan['prompt']} & {n_nat}/50 & {', '.join(parts)} \\\\")
    for k, v in tot.items():
        put(f"gen/total/{k}", v)
    return "\n".join(rows) + "\n"


def swaps_table() -> str:
    d = json.loads((ZW / "demo_swap" / "outputs" / "report" / "numbers.json").read_text())["closed_loop"]
    names = [("all_task", "task demonstration"), ("img_mm", "images from the paired task"),
             ("state_mm", "states from the paired task"), ("act_mm", "actions from the paired task"),
             ("state_act_mm", "states and actions from the paired task"), ("all_mm", "all three from the paired task")]
    parts = json.loads((ZW / "cf_official" / "outputs" / "report" / "numbers.json").read_text())["parts"]
    off_key = {"all_task": "task", "img_mm": "images", "state_mm": "states", "act_mm": "actions",
               "state_act_mm": "states_actions", "all_mm": "all"}
    rows = []
    for k, lab in names:
        a, b = d["cf_a2"][k]["total"], d["cf_a2_demo_siglip"][k]["total"]
        c = parts[f"{off_key[k]}/held"]
        put(f"swaps/cf_a2/{k}", [a["success"], a["other_success"]])
        put(f"swaps/cf_a2_demo_siglip/{k}", [b["success"], b["other_success"]])
        put(f"swaps/official/{k}", [c["official"], c["official_other"]])
        rows.append(f"{lab} & {a['success']} & {a['other_success']} & {b['success']} & {b['other_success']} & "
                    f"{c['official']} & {c['official_other']} \\\\")
    return "\n".join(rows) + "\n"


def toy_shape_numbers() -> None:
    """Toy model, kept shape cue partly or fully removed on the re-drawn pairs (toy_icl.py --shape --shape_jitter J /
    --shape_same; fixmix 0.4, decoupled, 10k steps, seed 0): unseen-task success, and the noise norm relative to the median
    distance between two objects' shape features (computed from the same 32-dim N(0, 1) features)."""
    runs = RL / "toy" / "runs"
    for name in ["shape_fixmix0.4_s0", "shape_fixmix0.4_s1_10k", "shapejit1_fixmix0.4_s0_10k", "shapejit2_fixmix0.4_s0_10k",
                 "shapejit4_fixmix0.4_s0_10k", "shapesame_fixmix0.4_s0_10k", "shapejit1_fixmix0.4_s1_10k",
                 "shapejit2_fixmix0.4_s1_10k", "shapesame_fixmix0.4_s1_10k", "shapesame_fixmix0.4_s2_10k",
                 "shapesame_instr_fixmix0.4_nat_s0_10k", "shapesame_instr_fixmix0.4_nat_s1_10k",
                 *[f"shapepool_fixmix0.4_s{i}_10k" for i in range(4)], *[f"shapetgt_fixmix0.4_s{i}_10k" for i in range(4)],
                 *[f"shapepool_absent_fixmix0.4_s{i}_10k" for i in range(3)],
                 *[f"shapetgt_absent_fixmix0.4_s{i}_10k" for i in range(3)],
                 "shapetgt_instr_fixmix0.4_nat_s0_10k", "shapetgt_instr_fixmix0.4_nat_s1_10k"]:
        f = runs / f"{name}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ev = [e for e in d["evals"] if e["step"] == 10000][0]
        for c in ("none", "shift", "swap"):
            put(f"toy_shape/{name}/held_tasks/{c}", round(100 * ev[f"held_tasks/{c}"]["success"], 1))
            if f"held_tasks/{c}/no_instr" in ev:
                put(f"toy_shape/{name}/held_tasks/{c}/no_instr", round(100 * ev[f"held_tasks/{c}/no_instr"]["success"], 1))
        put(f"toy_shape/{name}/args", {k: d["args"].get(k) for k in ("shape", "shape_jitter", "shape_same", "mix_prob",
                                                                      "p_dec", "steps", "seed", "shape_same_target",
                                                                      "shape_same_pool", "held_absent")})


def group_stats() -> str:
    """Groups of the 8 Object tasks: appearance (v2), shape (v3), same-shape (v4), spot-mate (v5), lenient spot-mate
    (v5 with held-out cues) and shuffled-scene (v6) groups: executions, successes, groups with at least two successful
    layouts and their episodes, group episodes whose target wears a held-out target's texture (milk, tomato sauce), and
    episodes whose shared mesh is a held-out target's. Returns the appendix table rows."""
    obj = [120, 121, 122, 123, 124, 126, 127, 129]
    kinds = [("relayout_app_v1", "appearance (v2)", "permuted textures, tint"),
             ("relayout_shape_v1", "shape (v3)", "+ geometry scaled by $[0.75,1.25]$ per axis"),
             ("relayout_same_v1", "same-shape (v4)", "every object the target's mesh, bank texture, tint"),
             ("relayout_mate_v1", "spot-mate (v5)", "every object another training target's mesh"),
             ("relayout_mate_held_v1", "spot-mate, held-out cues", "v5, held-out textures and meshes allowed"),
             ("relayout_shuffle_v1", "shuffled scene (v6)", "natural look, distractors replaced"),
             ("relayout_natmate_v1", "natural look (v9)", "natural looks, target category per group"),
             ("relayout_natretex_v1", "re-textured (v10)", "natural meshes, procedural or bank textures")]
    rows = []
    for ver, lab, desc in kinds:
        root = RL / "data" / ver
        if not all((root / f"task_{t}" / "summary.json").exists() for t in obj):
            continue
        c = collections.Counter()
        for t in obj:
            s_ = json.loads((root / f"task_{t}" / "summary.json").read_text())
            c["success"] += s_["num_success"]
            c["tried"] += s_["num_tried"]
            target = json.loads((RL / "data" / "relayout_v1" / f"task_{t}" / "plan.json").read_text())["spec"]["target"]
            for g in (root / f"task_{t}").glob("g*"):
                eps = sorted(g.glob("m*_s*"))
                if len(eps) >= 2:
                    c["groups_used"] += 1
                    c["episodes_used"] += len(eps)
                    m0 = json.loads((eps[0] / "meta.json").read_text())
                    if m0.get("retextured"):  # v10: groups with a same-mesh distractor, procedural texture maps
                        c["same_mesh_groups"] += m0["same_mesh"] is not None
                        c["objects"] += len(m0["textures"])
                        c["procedural_objects"] += sum(v.startswith("proc:") for v in m0["textures"].values())
                for ep in eps:
                    m = json.loads((ep / "meta.json").read_text())
                    c["episodes"] += 1
                    held_cat = m.get("target_cat") in ("milk", "tomato_sauce")  # v9 / v10: the target's category
                    if "textures" in m or "appearance" in m:
                        tex = m["textures"][target] if "textures" in m else m["appearance"]["texture_from"][target]
                        c["held_texture_on_target"] += tex.replace("_1", "") in ("milk", "tomato_sauce")
                    elif m.get("natural"):  # v9: natural look, so a held-out category is also its texture
                        c["held_texture_on_target"] += held_cat
                    c["held_mesh"] += m.get("same_shape") in ("milk", "tomato_sauce") or held_cat
        for k, v in c.items():
            put(f"groups/{ver}/object/{k}", v)
        rows.append(f"{lab} & {desc} & {c['success']}/{c['tried']} & {c['groups_used']} & {c['episodes_used']} & "
                    f"{c['held_texture_on_target']} & {c['held_mesh']} \\\\")
    return "\n".join(rows) + "\n"


OFFICIAL_RUNS = ("official", "official_run2", "official_run3")  # cf_official: ContextFlow's released weights, runs 1-3


def replay_table() -> str:
    """Table replay (Sec. 2): held-out success per perturbation, O1+O2 unperturbed, share of the unperturbed successes
    lost to the old place after the 10 cm shift. Our models and references from outputs/report/layout_tables.json; the
    released ContextFlow weights (mean of three runs, our protocol) from cf_official/outputs/report/numbers.json."""
    T = json.loads((RL / "outputs" / "report" / "layout_tables.json").read_text())["tables"]
    off = json.loads((ZW / "cf_official" / "outputs" / "report" / "numbers.json").read_text())
    A, C = off["agg"], off["compare"]

    def ours(m):
        held = {p: T[f"{m}|held|{p}"] for p in ("none", "shift5", "shift10", "swap")}
        for p, a in held.items():
            put(f"replay_table/{m}/{p}", [a["success"], a["n"]])
        nO = held["none"]["per_task"]["O1"] + held["none"]["per_task"]["O2"]
        lost, base = held["shift10"]["lost_old"], held["shift10"]["none_success"]
        put(f"replay_table/{m}/none_object", [nO, 100])
        put(f"replay_table/{m}/shift10_lost_old", [lost, base])
        return [f"{100 * held[p]['rate']:.1f}" for p in ("none", "shift5", "shift10")] + \
               [f"{100 * held['swap']['rate']:.0f}", f"{nO}", f"{100 * lost / base:.0f}\\%"]

    def official():
        tot = collections.Counter()
        for r in OFFICIAL_RUNS:
            for p in ("none", "shift5", "shift10", "swap"):
                a = A[f"{r}/{p}/held"]
                put(f"replay_table/{r}/{p}", [a["success"], a["n"]])
                tot[p] += a["success"]
                tot[p + "_n"] += a["n"]
            tot["none_object"] += A[f"{r}/none/held_object"]["success"]
            f = A[f"{r}/shift10/held"]
            put(f"replay_table/{r}/shift10_lost_old", [f["none_success_fate"].get("fail_old", 0), f["none_success"]])
            tot["lost"] += f["none_success_fate"].get("fail_old", 0)
            tot["base"] += f["none_success"]
            put(f"replay_table/{r}/swap_first_close_old", [A[f"{r}/swap/held"]["first_close"]["old"], A[f"{r}/swap/held"]["n"]])
        k = len(OFFICIAL_RUNS)
        put("replay_table/official_mean", {p: 100 * tot[p] / tot[p + "_n"] for p in ("none", "shift5", "shift10", "swap")})
        put("replay_table/official_mean/none_object", tot["none_object"] / k)
        put("replay_table/official_mean/shift10_lost_old", [tot["lost"], tot["base"]])
        r = C["replay_open/none/held"]
        put("replay_table/official/vs_replay_open_none", [r["a"], r["b"], r["only_a"], r["only_b"], r["p"]])
        # runs 2 and 3 against open-loop replay, paired by (task, initial state) from the per-trial results
        rep = {}
        for tk, (suite, tid) in {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
                                 "O2": ("libero_object", 5)}.items():
            d = json.loads((RL / "outputs" / "eval" / "replay_open" / "none" / suite / f"task_{tid:02d}.json").read_text())
            rep[tk] = {int(x["trial"]): bool(x["success"]) for x in d["trials"]}
        for run in OFFICIAL_RUNS:
            only_a = only_b = 0
            for tk in rep:
                sc = {int(i): bool(v) for i, v in off["cells"][f"{run}/none/{tk}"]["succ"].items()}
                only_a += sum(sc[i] and not rep[tk][i] for i in rep[tk])
                only_b += sum(rep[tk][i] and not sc[i] for i in rep[tk])
            put(f"replay_table/{run}/vs_replay_open_none_paired", [only_a, only_b, round(mcnemar_p(only_a, only_b), 4)])
        for part in ("images", "states", "actions"):
            put(f"replay_table/official/parts_{part}", [off["parts"][f"{part}/held"]["official"], 200])
        put("replay_table/official/parts_states/O2_paired_task_done", [off["parts"]["states/O2"]["official_other"], 50])
        return [f"{100 * tot[p] / tot[p + '_n']:.1f}" for p in ("none", "shift5", "shift10")] + \
               [f"{100 * tot['swap'] / tot['swap_n']:.0f}", f"{tot['none_object'] / k:.0f}",
                f"{100 * tot['lost'] / tot['base']:.0f}\\%"]

    rows = [("Replay (open loop)", ours("replay_open")), None,
            ("ContextFlow, released (3 runs)", official()),
            ("\\cfs{}", ours("cf_a2")), ("\\cfsd{}", ours("cf_a2_demo_siglip")), ("\\vr{}", ours("vid_a_robot")), None,
            ("B1 (fine-tuned)", ours("b1")), None,
            "\\multicolumn{7}{l}{\\emph{no learning: demonstration path moved with the objects}}",
            ("\\quad oracle displacements", ours("track_oracle")), ("\\quad DINOv2 correspondence", ours("track_dino"))]
    out = []
    for r in rows:
        if r is None:
            out.append("\\midrule")
        elif isinstance(r, str):
            out.append(r + " \\\\")
        else:
            out.append(f"{r[0]} & " + " & ".join(r[1]) + " \\\\")
    return "\n".join(out) + "\n"


def replay_ratio_table() -> str | None:
    """Appendix table: observation-blind replay of a paired demonstration across datasets (relayout.replay_ratio ->
    outputs/report/replay_ratio.json): replay MSE / task-mean-chunk MSE with a bootstrap 95% interval over tasks."""
    p = RL / "outputs" / "report" / "replay_ratio.json"
    if not p.exists():
        return None
    R = json.loads(p.read_text())["results"]
    spec = [("libero_all_native", "LIBERO, all 40 tasks (ContextFlow's pairs)", "EE delta, 10"),
            ("libero_spatial_native", "\\quad LIBERO-Spatial", "EE delta, 10"), ("libero_object_native", "\\quad LIBERO-Object", "EE delta, 10"),
            ("libero_goal_native", "\\quad LIBERO-Goal", "EE delta, 10"), ("libero10_native", "\\quad LIBERO-10", "EE delta, 10"),
            ("libero16_coupled", "our 16 tasks, coupled pairs", "EE delta, 10"),
            ("libero16_decoupled", "our 16 tasks, decoupled pairs", "EE delta, 10"),
            ("libero_plus", "LIBERO-Plus training data, 40 tasks", "EE delta, 10"),
            ("robotwin2_clean", "RoboTwin 2.0, 6 tasks, clean", "joint, 15"),
            ("robotwin2_randomized", "RoboTwin 2.0, 6 tasks, randomized", "joint, 15"),
            ("piper_real", "real bimanual stacking (Piper), 2 tasks", "joint, 15")]
    rows = []
    for k, lab, act in spec:
        if k not in R:
            continue
        r = R[k]
        put(f"replay_ratio/{k}", [round(r["ratio"], 3), [round(x, 3) for x in r["ratio_ci95"]], r["n_tasks"]])
        rows.append(f"{lab} & {act} & {r['ratio']:.2f} & [{r['ratio_ci95'][0]:.2f}, {r['ratio_ci95'][1]:.2f}] \\\\")
    return "\n".join(rows) + "\n"


def retarget_table() -> str:
    """Table retarget (Sec. 2): CF* (layout_tables.json / layout_tables_r7.json) and the released ContextFlow run 1
    (cf_official numbers.json, ext/report/numbers_ext.json) with the test demonstration as recorded and translated to the
    objects' current places: held-out success, swap per task, share of unperturbed successes lost to the old place."""
    T = json.loads((RL / "outputs" / "report" / "layout_tables_r7.json").read_text())["tables"]
    off = json.loads((ZW / "cf_official" / "outputs" / "report" / "numbers.json").read_text())["agg"]
    ext = json.loads((ZW / "cf_official" / "outputs" / "eval" / "ext" / "report" / "numbers_ext.json").read_text())["rt"]
    rows = []
    for m, lab in (("cf_a2", "\\cfs{}, as recorded"), ("cf_a2_rt", "\\cfs{}, translated")):
        a = {p: T[f"{m}|held|{p}"] for p in ("none", "shift5", "shift10", "swap")}
        lost = a["shift10"]["lost_old"] / a["shift10"]["none_success"]
        for p in a:
            put(f"retarget/{m}/{p}", [a[p]["success"], a[p]["n"]])
        put(f"retarget/{m}/shift10_lost_old", [a["shift10"]["lost_old"], a["shift10"]["none_success"]])
        rows.append(f"{lab} & " + " & ".join(f"{100 * a[p]['rate']:.1f}" for p in ("none", "shift5", "shift10")) +
                    f" & {2 * a['swap']['per_task']['O1']} & {2 * a['swap']['per_task']['O2']} & {100 * lost:.0f}\\% \\\\")
    rows.append("\\midrule")
    # released run 1, as recorded (main task) and translated (extension)
    a = {p: off[f"official/{p}/held"] for p in ("none", "shift5", "shift10")}
    sw = {t: off[f"official/swap/{t}"] for t in ("O1", "O2")}
    f = off["official/shift10/held"]
    lost = f["none_success_fate"].get("fail_old", 0) / f["none_success"]
    rows.append("ContextFlow (released), as recorded & " + " & ".join(f"{100 * a[p]['success'] / a[p]['n']:.1f}" for p in a) +
                f" & {2 * sw['O1']['success']} & {2 * sw['O2']['success']} & {100 * lost:.0f}\\% \\\\")
    b = {p: ext[f"rt_{p}/held"] for p in ("none", "shift5", "shift10")}
    sb = {t: ext[f"rt_swap/{t}"] for t in ("O1", "O2")}
    fb = ext["rt_shift10/held"]["fate_vs_rt_none"]
    for p in b:
        put(f"retarget/official_rt/{p}", [b[p]["success"], b[p]["n"]])
    put("retarget/official_rt/swap", [sb["O1"]["success"], sb["O2"]["success"], 50])
    put("retarget/official_rt/swap_O1_first_close_old", [sb["O1"]["first_close"]["old"], sb["O1"]["n"]])
    put("retarget/official_rt/shift10_lost_old", [fb["fail_old"], fb["base_success"]])
    rows.append("ContextFlow (released), translated & " + " & ".join(f"{100 * b[p]['success'] / b[p]['n']:.1f}" for p in b) +
                f" & {2 * sb['O1']['success']} & {2 * sb['O2']['success']} & {100 * fb['fail_old'] / fb['base_success']:.0f}\\% \\\\")
    return "\n".join(rows) + "\n"


def main_table() -> str | None:
    """Table main: held-out success per perturbation, share lost to the old place at shift10, training-task shift10 /
    swap; from outputs/report/layout_tables.json (python -m relayout.report)."""
    p = RL / "outputs" / "report" / "layout_tables.json"
    if not p.exists():
        return None
    T = json.loads(p.read_text())["tables"]
    rows = []
    spec = [("cf_a2", "\\cfs{} (original pairs)"), ("rl_cpl", "\\coupled{} (coupled)"), ("rl_dec", "\\ours{} (decoupled)"),
            ("rl_mate_held", "\\oursheld{} (+ held-out cues)"), ("rl_mate_held_shf", "\\oursheldshf{} (+ shuffled scenes)"),
            ("rl_mate_held_shf_s43", "\\quad seed 43"),
            ("rl_mate_nat_shf", "\\oursnat{} (+ natural-look groups)"), ("rl_mate_nat_shf_s43", "\\quad seed 43"),
            ("rl_mate_rtx_shf", "\\oursrtx{} (+ re-textured natural meshes)"), ("rl_mate_rtx_shf_s43", "\\quad seed 43"),
            "\\multicolumn{8}{l}{\\emph{demonstration only (empty instruction)}}",
            ("cf_a2_np", "\\quad \\cfs{}"), ("rl_dec_np", "\\quad \\ours{}"), ("rl_mate_held_shf_np", "\\quad \\oursheldshf{}"),
            ("rl_mate_held_shf_s43_np", "\\quad \\oursheldshf{}, seed 43"),
            ("rl_mate_nat_shf_np", "\\quad \\oursnat{}"), ("rl_mate_nat_shf_s43_np", "\\quad \\oursnat{}, seed 43"),
            ("rl_mate_rtx_shf_np", "\\quad \\oursrtx{}"), ("rl_mate_rtx_shf_s43_np", "\\quad \\oursrtx{}, seed 43"),
            None, ("b1", "B1 (fine-tuned)"), ("b0", "B0 (instruction)")]
    for s in spec:
        if s is None:
            rows.append("\\midrule")
            continue
        if isinstance(s, str):  # a sub-heading row, kept only if one of the rows below it has results
            rows.append(s + " \\\\")
            continue
        m, lab = s
        if not any(f"{m}|{g}|{p_}" in T for g in ("held", "train") for p_ in ("none", "shift5", "shift10", "swap")):
            continue  # not evaluated (yet)
        cells = []
        for p_ in ("none", "shift5", "shift10", "swap"):
            a = T.get(f"{m}|held|{p_}")
            cells.append("--" if a is None else (f"{100 * a['rate']:.1f}" if p_ != "swap" else f"{100 * a['rate']:.0f}"))
            if a is not None:
                put(f"main/{m}/held/{p_}", [a["success"], a["n"]])
        a = T.get(f"{m}|held|shift10")
        if a is not None and a.get("none_success"):
            cells.append(f"{100 * a['lost_old'] / a['none_success']:.0f}\\%")
            put(f"main/{m}/held/shift10_lost_old", [a["lost_old"], a["none_success"]])
        else:
            cells.append("--")
        for p_ in ("shift10", "swap"):
            a = T.get(f"{m}|train|{p_}")
            cells.append("--" if a is None else f"{100 * a['rate']:.0f}")
            if a is not None:
                put(f"main/{m}/train/{p_}", [a["success"], a["n"]])
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    # drop a sub-heading that has no row under it
    rows = [r for i, r in enumerate(rows) if not (r.startswith("\\multicolumn") and (i + 1 == len(rows) or not rows[i + 1].startswith("\\quad")))]
    return "\n".join(rows) + "\n"


def per_task_table() -> str | None:
    """App. per-task table: successes of 50 per held-out task (S1 S2 O1 O2) unperturbed and after the 10 cm shift, and
    the O1 / O2 swaps, from outputs/report/layout_tables.json (python -m relayout.report)."""
    p = RL / "outputs" / "report" / "layout_tables.json"
    if not p.exists():
        return None
    T = json.loads(p.read_text())["tables"]
    spec = [("replay_open", "Replay (open loop)"), ("cf_a2", "\\cfs{}"), ("cf_a2_demo_siglip", "\\cfsd{}"), ("vid_a_robot", "\\vr{}"),
            ("b1", "B1 (fine-tuned)"), ("rl_cpl", "\\coupled{}"), ("rl_dec", "\\ours{}"), ("rl_app", "\\oursapp{}"),
            ("rl_app8", "\\oursapp{}, share 0.8"), ("rl_shape", "\\oursshape{}"), ("rl_same", "\\ourssame{}"),
            ("rl_mate_held", "\\oursheld{}"), ("rl_mate_held_shf", "\\oursheldshf{}"),
            ("rl_mate_held_shf_s43", "\\oursheldshf{}, seed 43"), ("rl_mate_shf", "\\oursmateshf{}"),
            ("rl_mate_held_shf_sw", "\\oursheldshf{}-SW"), ("rl_mate_held_shf_swo", "\\oursheldshf{}-SWO"),
            ("rl_mate_proc_shf", "\\oursproc{}"), ("rl_mate_nat_shf", "\\oursnat{}"),
            ("rl_mate_nat_shf_s43", "\\oursnat{}, seed 43"), ("rl_mate_rtx_shf", "\\oursrtx{}"),
            ("rl_mate_rtx_shf_s43", "\\oursrtx{}, seed 43"),
            "\\multicolumn{11}{l}{\\emph{demonstration only (empty instruction)}}",
            ("cf_a2_np", "\\quad \\cfs{}"), ("rl_dec_np", "\\quad \\ours{}"), ("rl_app_np", "\\quad \\oursapp{}"),
            ("rl_app8_np", "\\quad \\oursapp{}, share 0.8"), ("rl_same_np", "\\quad \\ourssame{}"),
            ("rl_mate_held_np", "\\quad \\oursheld{}"), ("rl_mate_held_shf_np", "\\quad \\oursheldshf{}"),
            ("rl_mate_held_shf_s43_np", "\\quad \\oursheldshf{}, seed 43"), ("rl_mate_shf_np", "\\quad \\oursmateshf{}"),
            ("rl_mate_held_shf_sw_np", "\\quad \\oursheldshf{}-SW"), ("rl_mate_held_shf_swo_np", "\\quad \\oursheldshf{}-SWO"),
            ("rl_mate_proc_shf_np", "\\quad \\oursproc{}"), ("rl_mate_nat_shf_np", "\\quad \\oursnat{}"),
            ("rl_mate_nat_shf_s43_np", "\\quad \\oursnat{}, seed 43"), ("rl_mate_rtx_shf_np", "\\quad \\oursrtx{}"),
            ("rl_mate_rtx_shf_s43_np", "\\quad \\oursrtx{}, seed 43")]
    rows = []
    for s_ in spec:
        if isinstance(s_, str):
            rows.append(s_ + " \\\\")
            continue
        m, lab = s_
        if f"{m}|held|none" not in T:
            continue
        cells = []
        for p_, tasks in (("none", ("S1", "S2", "O1", "O2")), ("shift10", ("S1", "S2", "O1", "O2")), ("swap", ("O1", "O2"))):
            a = T.get(f"{m}|held|{p_}")
            for k in tasks:
                v = None if a is None else a["per_task"].get(k)
                cells.append("--" if v is None else str(v))
                if v is not None:
                    put(f"pertask/{m}/{p_}/{k}", v)
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    rows = [r for i, r in enumerate(rows) if not (r.startswith("\\multicolumn") and (i + 1 == len(rows) or not rows[i + 1].startswith("\\quad")))]
    return "\n".join(rows) + "\n" if rows else None


def r8_scene_task_numbers() -> None:
    """R8 (LIBERO-90 46-54 without 51): the four tasks whose target belongs to no LIBERO-10 training task of the scene
    (48 ketchup, 49 tomato sauce in scene 1, whose training task puts the alphabet soup and the cream cheese into the
    basket; 52 milk, 53 orange juice in scene 2, whose training tasks put the alphabet soup and the tomato sauce, or the
    cream cheese and the butter, into the basket). Per model, unperturbed, from the layout files in outputs/eval_l90:
    first grasps at an object of a training task of the scene, episodes that lift both objects of one such task, episodes
    that lift the target, successes (numbers.json r8scene/<model>)."""
    scene = {46: 1, 47: 1, 48: 1, 49: 1, 50: 2, 52: 2, 53: 2, 54: 2}
    pairs = {1: [{"alphabet_soup_1", "cream_cheese_1"}], 2: [{"alphabet_soup_1", "tomato_sauce_1"}, {"cream_cheese_1", "butter_1"}]}
    for m in ("replay_open", "cf_a2", "cf_a2_np", "rl_cpl", "rl_dec", "rl_dec_np", "rl_app_np", "rl_app8_np", "rl_same_np",
              "rl_mate_held_np", "rl_mate_held_shf_np", "rl_mate_shf_np"):
        n = first = pair = lifted_t = succ = 0
        for t in (48, 49, 52, 53):
            f = RL / "outputs" / "eval_l90" / m / "none" / "libero_90" / f"task_{t:02d}.layout.json"
            if not f.exists():
                n = -1
                break
            L = json.loads(f.read_text())
            objs = set().union(*pairs[scene[t]])
            for tr in L["trials"]:
                fc = (tr.get("first_close") or {}).get("nearest_object_now")
                lifted = set(tr.get("lifted") or [])
                n += 1
                first += fc in objs
                pair += any(p <= lifted for p in pairs[scene[t]])
                lifted_t += L["spec"]["target"] in lifted
                succ += bool(tr["done"])
        if n > 0:
            put(f"r8scene/{m}", {"n": n, "first_at_scene_task_object": first, "lifted_scene_task_pair": pair,
                                 "target_lifted": lifted_t, "success": succ})


def first_close_numbers() -> None:
    """First closures nearer the target's new or old place after the 10 cm shift and the swap (layout records'
    first_close.dist_target_new / _old), and first grasps in the distractor substitutions D1 / D2 (relayout.novel; O1's
    scene with the cream cheese on spot B replaced by the popcorn or the bbq sauce, outputs/eval_dsub), for the models
    of Sec. 5.2 (numbers.json fc/<model>/<task>/<perturb> = [nearer new, nearer old, episodes], dsub/<model>/<task>)."""
    import sys

    sys.path.insert(0, str(RL / "code"))
    from relayout import grasps as _grasps

    models = ("rl_mate_held_shf_np_10000", "rl_mate_held_shf_10000", "rl_mate_held_shf_np", "rl_mate_held_shf",
              "rl_mate_held_shf_s43_np", "rl_mate_held_shf_s43", "rl_mate_held_np", "rl_mate_held", "cf_a2", "cf_a2_np",
              "rl_mate_held_shf_sw_10000", "rl_mate_held_shf_sw_np_10000", "rl_mate_nat_shf_10000", "rl_mate_nat_shf_np_10000",
              "rl_mate_nat_shf", "rl_mate_nat_shf_np", "rl_mate_nat_shf_s43", "rl_mate_nat_shf_s43_np",
              "rl_mate_rtx_shf_10000", "rl_mate_rtx_shf_np_10000", "rl_mate_rtx_shf", "rl_mate_rtx_shf_np",
              "rl_mate_rtx_shf_s43", "rl_mate_rtx_shf_s43_np")
    for m in models:
        for k in ("O1", "O2", "N1", "N2", "N3"):
            for p_ in ("shift10", "swap"):
                f = _grasps.layout_file(m, p_, k)
                if not f.exists():
                    continue
                tr = json.loads(f.read_text())["trials"]
                fcs = [t["first_close"] for t in tr if t.get("first_close")]
                new = sum(fc["dist_target_new"] <= fc["dist_target_old"] for fc in fcs)
                put(f"fc/{m}/{k}/{p_}", [new, len(fcs) - new, len(tr)])
        for k in ("O1", "O2", "N1", "N2", "N3"):  # first grasps after the swap (numbers.json swapgrasp/<model>/<task>)
            c = _grasps.cell(m, "swap", k)
            if c is not None:
                put(f"swapgrasp/{m}/{k}", {"success": c["success"], "n": c["n"], "first_grasp": c["first_grasp"]})
        for k in ("D1", "D2"):
            c = _grasps.cell(m, "none", k)
            if c is not None:
                put(f"dsub/{m}/{k}", {"success": c["success"], "n": c["n"], "first_grasp": c["first_grasp"]})


def pairfit_table() -> str | None:
    """App. pairfit: per model, samples nearer the demonstration's own actions than the expert's / samples where the two
    differ, per group kind and layout kind (relayout.pairfit; outputs/report/pairfit/<model>[_np].json)."""
    d = RL / "outputs" / "report" / "pairfit"
    spec = [("cf_a2", "\\cfs{}"), ("rl_dec", "\\ours{}"), ("rl_mate_held", "\\oursheld{}"),
            ("rl_mate_held_shf_10000", "\\oursheldshf{} (10k steps)"), ("rl_mate_held_shf", "\\oursheldshf{}"),
            ("rl_mate_held_shf_s43", "\\oursheldshf{}, seed 43")]
    rows = []
    for m, lab in spec:
        f, fn = d / f"{m}.json", d / f"{m}_np.json"
        if not f.exists():
            continue
        S = json.loads(f.read_text())["summary"]
        cells = []
        for k in ("identity|shift", "identity|swap", "shuffled|shift", "shuffled|swap"):
            v = S[k]
            cells.append(f"{round(v['nearer_demo_separated'] * v['n_separated'])}/{v['n_separated']}")
        if fn.exists():
            v = json.loads(fn.read_text())["summary"]["shuffled|swap"]
            cells.append(f"{round(v['nearer_demo_separated'] * v['n_separated'])}/{v['n_separated']}")
        else:
            cells.append("--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n" if rows else None


def swap_pair_shares() -> None:
    """Share of the Object training tasks' group pairs that involve a swap layout (target or demonstration), under the
    draws of relayout.data (target layout uniform over the group's layouts, demonstration uniform over the others), per
    group directory (numbers.json swappairs/<directory>); layouts 5 and 6 of these tasks are their two swaps
    (data/relayout_v1/task_*/plan.json)."""
    obj = sorted(t for t in range(120, 130) if (RL / "data" / "relayout_v1" / f"task_{t}" / "plan.json").exists())
    swaps = {t: {m["mode"] for m in json.loads((RL / "data" / "relayout_v1" / f"task_{t}" / "plan.json").read_text())["modes"]
                 if m["kind"] == "swap"} for t in obj}
    for name in ("relayout_mate_held_v1", "relayout_shuffle_v1", "relayout_mate_held_v2", "relayout_shuffle_v2",
                 "relayout_mate_held_swap_v1", "relayout_shuffle_swap_v1", "relayout_mate_proc_v1", "relayout_natmate_v1",
                 "relayout_mate_nat_v1", "relayout_natretex_v1", "relayout_mate_rtx_v1"):
        if not (RL / "data" / name).exists():
            continue
        num = den = 0.0
        for t in obj:
            for g in sorted((RL / "data" / name / f"task_{t}").glob("g*")):
                lays = sorted({json.loads(f.read_text())["layout"] for f in g.glob("m*_s*/meta.json")})
                if len(lays) < 2:
                    continue
                w = 1.0 / len(lays) / (len(lays) - 1)
                for tl in lays:
                    for cl in lays:
                        if cl != tl:
                            den += w
                            num += w * (tl in swaps[t] or cl in swaps[t])
        if den:
            put(f"swappairs/{name}", round(num / den, 3))


def checkpoint_numbers() -> None:
    """Layout cells quoted in the text that Table main does not hold (outputs/report/layout_tables.json; numbers.json
    layout/<model>/<held|train>/<perturbation> = [successes, episodes]): intermediate checkpoints (v7, rl_mate_held_shf_sw,
    was stopped after its 10k check; v9, v10 and the appearance-group policy are also quoted at 10k) and final models
    without a row (appearance and same-shape groups, the second seeds of the pairing rule)."""
    p = RL / "outputs" / "report" / "layout_tables.json"
    if not p.exists():
        return
    T = json.loads(p.read_text())["tables"]
    for m in ("rl_mate_held_shf_sw_10000", "rl_mate_held_shf_sw_np_10000", "rl_mate_held_shf_10000", "rl_mate_held_shf_np_10000",
              "rl_mate_nat_shf_10000", "rl_mate_nat_shf_np_10000", "rl_mate_rtx_shf_10000", "rl_mate_rtx_shf_np_10000",
              "rl_app_10000", "rl_app_np_10000",
              # final models quoted in the text without a row in Table main
              "rl_app", "rl_same", "rl_dec_s43", "rl_cpl_s43"):
        for g in ("held", "train"):
            for p_ in ("none", "shift5", "shift10", "swap"):
                a = T.get(f"{m}|{g}|{p_}")
                if a is not None:
                    put(f"layout/{m}/{g}/{p_}", [a["success"], a["n"]])
                    put(f"layout/{m}/{g}/{p_}/per_task", a["per_task"])


def paired_numbers() -> None:
    """Paired exact McNemar tests quoted in the text (outputs/report/layout_tables.json "paired"; numbers.json
    paired/<a>|<b>|<group>|<perturbation> = [episodes only a solves, episodes only b solves, p])."""
    p = RL / "outputs" / "report" / "layout_tables.json"
    if not p.exists():
        return
    P = json.loads(p.read_text())["paired"]
    for k in ("rl_dec_s43|rl_cpl_s43|train|shift10", "rl_cpl|rl_dec|train|shift10", "cf_a2|rl_mate_nat_shf|held|swap",
              "cf_a2|rl_mate_nat_shf|held|shift10", "cf_a2|rl_mate_nat_shf|held|none", "rl_mate_held_shf|rl_mate_nat_shf|held|swap",
              "rl_mate_held_shf_s43|rl_mate_nat_shf|held|swap", "rl_mate_held_shf_s43|rl_mate_nat_shf_s43|held|swap",
              "cf_a2|rl_mate_nat_shf_s43|held|swap", "cf_a2|rl_mate_nat_shf_s43|held|shift10"):
        if k in P:
            put(f"paired/{k}", [P[k]["only_a"], P[k]["only_b"], float(f"{P[k]['p']:.3g}")])


def pairfit_numbers() -> None:
    """Offline fit of the Object training tasks' group pairs (relayout.pairfit, outputs/report/pairfit/<model>[_np].json):
    per model and (group kind | layout kind), the samples whose prediction is nearer the demonstration's own actions than
    the expert's, among the samples where the two references are separated (numbers.json pairfit/<model>/<key> =
    [nearer the demonstration, separated samples, mean d_expert, mean d_demo]); _np: empty instruction on the shuffled-scene
    targets."""
    d = RL / "outputs" / "report" / "pairfit"
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        S = json.loads(f.read_text())["summary"]
        _pairfit_put(f, S)
    # the same fit on the natural-look groups of v9 (outputs/report/pairfit_nat): swap samples split by whether the target
    # is a training target's category or the held-out milk / tomato sauce (numbers.json pairfit_nat/<model>/swap|<split>)
    dn = RL / "outputs" / "report" / "pairfit_nat"
    for f in sorted(dn.glob("*.json")) if dn.exists() else []:
        R = json.loads(f.read_text())
        cnt = {"train": [0, 0], "held": [0, 0]}
        for r in R["records"]:
            if r["group_kind"] != "identity" or r["kind"] != "swap" or r["sep"] <= R["sep_threshold"]:
                continue
            m = next(pathlib.Path(R["args"]["app_dir"]).glob(f"task_{r['task']}/{r['group']}/m{r['layout']:02d}_s*/meta.json"))
            c = cnt["held" if json.loads(m.read_text())["target_cat"] in ("milk", "tomato_sauce") else "train"]
            c[0] += r["d_demo"] < r["d_expert"]
            c[1] += 1
        for k, v in cnt.items():
            put(f"pairfit_nat/{f.stem}/swap|{k}", v)
    # the same fit on the re-textured natural-mesh groups of v10 (outputs/report/pairfit_rtx): separated swap samples
    # nearer the demonstration, in all and split by the target's texture (procedural / bank), by a same-mesh distractor
    # (same / distinct) and by the target's category (a training target's / the milk or tomato sauce):
    # numbers.json pairfit_rtx/<model>/swap|<split> = [nearer the demonstration, separated samples]
    dr = RL / "outputs" / "report" / "pairfit_rtx"
    for f in sorted(dr.glob("*.json")) if dr.exists() else []:
        R = json.loads(f.read_text())
        cnt = {}
        for r in R["records"]:
            if r["group_kind"] != "identity" or r["kind"] != "swap" or r["sep"] <= R["sep_threshold"]:
                continue
            m = json.loads(next(pathlib.Path(R["args"]["app_dir"]).glob(
                f"task_{r['task']}/{r['group']}/m{r['layout']:02d}_s*/meta.json")).read_text())
            tgt = json.loads((RL / "data" / "relayout_v1" / f"task_{r['task']}" / "plan.json").read_text())["spec"]["target"]
            keys = ("all", "proc" if m["textures"][tgt].startswith("proc:") else "bank",
                    "same" if m["same_mesh"] else "distinct",
                    "held" if m["target_cat"] in ("milk", "tomato_sauce") else "train")
            for k in keys:
                c = cnt.setdefault(k, [0, 0])
                c[0] += r["d_demo"] < r["d_expert"]
                c[1] += 1
        for k, v in cnt.items():
            put(f"pairfit_rtx/{f.stem}/swap|{k}", v)
    # the same fit on the procedural-texture groups of v8 (outputs/report/pairfit_proc), keys pairfit_proc/<model>/<key>
    dp = RL / "outputs" / "report" / "pairfit_proc"
    for f in sorted(dp.glob("*.json")) if dp.exists() else []:
        for k, v in json.loads(f.read_text())["summary"].items():
            if v.get("nearer_demo_separated") is not None:
                put(f"pairfit_proc/{f.stem}/{k}", [round(v["nearer_demo_separated"] * v["n_separated"]), v["n_separated"]])


def _pairfit_put(f, S) -> None:
    """numbers.json pairfit/<model>/<key> for one result file of relayout.pairfit (see pairfit_numbers)."""
    for k, v in S.items():
        if v.get("nearer_demo_separated") is None:
            continue
        put(f"pairfit/{f.stem}/{k}", [round(v["nearer_demo_separated"] * v["n_separated"]), v["n_separated"],
                                      round(v["d_expert"], 2), round(v["d_demo"], 2)])
    # identity-group swap samples by the target's texture (a held-out target's texture or another), separated ones
    R = json.loads(f.read_text())
    thr, app = R["sep_threshold"], R["args"]["app_dir"]
    cnt = {"held": [0, 0], "other": [0, 0]}
    for r in R["records"]:
        if r["group_kind"] != "identity" or r["kind"] != "swap" or r["sep"] <= thr:
            continue
        plan = json.loads((RL / "data" / "relayout_v1" / f"task_{r['task']}" / "plan.json").read_text())
        m = next(pathlib.Path(app).glob(f"task_{r['task']}/{r['group']}/m{r['layout']:02d}_s*/meta.json"))
        tex = json.loads(m.read_text())["textures"][plan["spec"]["target"]]
        c = cnt["held" if tex in ("milk", "tomato_sauce") else "other"]
        c[0] += r["d_demo"] < r["d_expert"]
        c[1] += 1
    put(f"pairfit/{f.stem}/identity|swap|texture", cnt)


def probe_table() -> str | None:
    """Scene-versus-demonstration probe (relayout.probe, outputs/eval_probe): first grasps at the demonstrated task's
    target / the scene's target / the object at the demonstrated spot, out of 50, for the two probes."""
    import sys

    sys.path.insert(0, str(RL / "code"))
    from relayout import probe as _probe

    spec = [("cf_a2_np", "\\cfs{}"), ("rl_cpl_np", "\\coupled{}"), ("rl_dec_np", "\\ours{}"), ("rl_app_np", "\\oursapp{}"),
            ("rl_same_np", "\\ourssame{}"),
            ("rl_mate_held_np", "\\oursheld{}"), ("rl_mate_held_shf_np_10000", "\\oursheldshf{} (10k steps)"),
            ("rl_mate_held_shf_np", "\\oursheldshf{}"), ("rl_mate_held_shf_s43_np", "\\oursheldshf{}, seed 43"),
            ("rl_mate_shf_np", "\\oursmateshf{}"), ("rl_mate_held_shf_sw_np", "\\oursheldshf{}-SW"),
            ("rl_mate_held_shf_swo_np", "\\oursheldshf{}-SWO"), ("rl_mate_proc_shf_np", "\\oursproc{}"),
            ("rl_mate_nat_shf_np_10000", "\\oursnat{} (10k steps)"), ("rl_mate_nat_shf_np", "\\oursnat{}"),
            ("rl_mate_nat_shf_s43_np", "\\oursnat{}, seed 43"), ("rl_mate_rtx_shf_np_10000", "\\oursrtx{} (10k steps)"),
            ("rl_mate_rtx_shf_np", "\\oursrtx{}"), ("rl_mate_rtx_shf_s43_np", "\\oursrtx{}, seed 43")]
    rows = []
    for m, lab in spec:
        cells = []
        for pr in ("from8", "from1"):
            c = _probe.cell(m, pr)
            if c is None:
                cells += ["--"] * 3
                continue
            k = c["kinds"]
            v = [k.get("demonstrated target", 0), k.get("scene's target", 0), k.get("object at the demonstrated spot", 0)]
            put(f"probe/{m}/{pr}", v + [c["n"]])
            cells += [str(x) for x in v]
        if any(x != "--" for x in cells):
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n" if rows else None


def heldout_objects_table() -> str | None:
    """Unperturbed held-out Object tasks (O1 milk, O2 tomato sauce) and the novel-object tasks N1-N3 (R9): successes and
    first grasps at the target, of 50 (relayout.grasps over the layout files)."""
    import sys

    sys.path.insert(0, str(RL / "code"))
    from relayout import grasps as _grasps

    spec = [("replay_open", "Replay (open loop)"), ("cf_a2", "\\cfs{}"), ("b1", "B1 (fine-tuned)"), ("rl_dec", "\\ours{}"),
            ("rl_app", "\\oursapp{}"), ("rl_app8", "\\oursapp{}, share 0.8"),
            ("rl_same", "\\ourssame{}"), ("rl_mate_held", "\\oursheld{}"), ("rl_mate_held_shf_10000", "\\oursheldshf{} (10k)"),
            ("rl_mate_held_shf", "\\oursheldshf{}"), ("rl_mate_held_shf_s43", "\\oursheldshf{}, seed 43"),
            ("rl_mate_shf", "\\oursmateshf{}"), ("rl_mate_held_shf_sw", "\\oursheldshf{}-SW"),
            ("rl_mate_held_shf_swo", "\\oursheldshf{}-SWO"), ("rl_mate_proc_shf", "\\oursproc{}"),
            ("rl_mate_nat_shf_10000", "\\oursnat{} (10k)"), ("rl_mate_nat_shf", "\\oursnat{}"),
            ("rl_mate_nat_shf_s43", "\\oursnat{}, seed 43"), ("rl_mate_rtx_shf", "\\oursrtx{}"),
            ("rl_mate_rtx_shf_s43", "\\oursrtx{}, seed 43"),
            "\\multicolumn{6}{l}{\\emph{demonstration only (empty instruction)}}",
            ("cf_a2_np", "\\quad \\cfs{}"), ("rl_dec_np", "\\quad \\ours{}"), ("rl_app8_np", "\\quad \\oursapp{}, share 0.8"),
            ("rl_same_np", "\\quad \\ourssame{}"),
            ("rl_mate_held_np", "\\quad \\oursheld{}"), ("rl_mate_held_shf_np_10000", "\\quad \\oursheldshf{} (10k)"),
            ("rl_mate_held_shf_np", "\\quad \\oursheldshf{}"), ("rl_mate_held_shf_s43_np", "\\quad \\oursheldshf{}, seed 43"),
            ("rl_mate_shf_np", "\\quad \\oursmateshf{}"), ("rl_mate_held_shf_sw_np", "\\quad \\oursheldshf{}-SW"),
            ("rl_mate_held_shf_swo_np", "\\quad \\oursheldshf{}-SWO"), ("rl_mate_proc_shf_np", "\\quad \\oursproc{}"),
            ("rl_mate_nat_shf_np_10000", "\\quad \\oursnat{} (10k)"), ("rl_mate_nat_shf_np", "\\quad \\oursnat{}"),
            ("rl_mate_nat_shf_s43_np", "\\quad \\oursnat{}, seed 43"), ("rl_mate_rtx_shf_np", "\\quad \\oursrtx{}"),
            ("rl_mate_rtx_shf_s43_np", "\\quad \\oursrtx{}, seed 43")]
    rows = []
    for s_ in spec:
        if isinstance(s_, str):
            rows.append(s_ + " \\\\")
            continue
        m, lab = s_
        cells, any_ = [], False
        for k in ("O1", "O2", "N1", "N2", "N3"):
            c = _grasps.cell(m, "none", k)
            if c is None:
                cells.append("--")
                continue
            any_ = True
            ft = c["first_grasp"].get(c["target"], 0)
            put(f"heldobj/{m}/{k}", [c["success"], ft, c["n"]])
            cells.append(f"{c['success']} ({ft})")
        if any_:
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    rows = [r for i, r in enumerate(rows) if not (r.startswith("\\multicolumn") and (i + 1 == len(rows) or not rows[i + 1].startswith("\\quad")))]
    return "\n".join(rows) + "\n" if rows else None


def extra_table(name: str) -> str | None:
    """R8 (LIBERO-90 living-room tasks, l90_tables.json) or R9 (novel objects, novel_tables.json) from
    relayout/code/relayout/report_l90.py: success per perturbation (%), share of the unperturbed successes lost to the old
    place after the 10 cm shift, first grasps at the swap partner."""
    p = RL / "outputs" / "report" / f"{name}_tables.json"
    if not p.exists():
        return None
    T = json.loads(p.read_text())["tables"]
    spec = [("replay_open", "Replay (open loop)"), ("b0", "B0 (instruction)"), ("b1n", "B1 (fine-tuned)"), ("b1l", "B1 (fine-tuned)"), ("cf_a2", "\\cfs{}"),
            ("rl_cpl", "\\coupled{}"), ("rl_dec", "\\ours{}"), ("rl_app", "\\oursapp{}"), ("rl_app8", "\\oursapp{}, share 0.8"),
            ("rl_shape", "\\oursshape{}"), ("rl_shape8", "\\oursshape{}, share 0.8"), ("rl_same", "\\ourssame{}"),
            ("rl_mate_held", "\\oursheld{}"), ("rl_mate_held_shf", "\\oursheldshf{}"),
            ("rl_mate_held_shf_s43", "\\oursheldshf{}, seed 43"), ("rl_mate_nat_shf", "\\oursnat{}"),
            ("rl_mate_nat_shf_s43", "\\oursnat{}, seed 43"), ("rl_mate_rtx_shf", "\\oursrtx{}"),
            ("rl_mate_rtx_shf_s43", "\\oursrtx{}, seed 43"),
            "\\multicolumn{7}{l}{\\emph{demonstration only (empty instruction)}}",
            ("cf_a2_np", "\\quad \\cfs{}"), ("rl_dec_np", "\\quad \\ours{}"), ("rl_app_np", "\\quad \\oursapp{}"),
            ("rl_app8_np", "\\quad \\oursapp{}, share 0.8"), ("rl_shape_np", "\\quad \\oursshape{}"),
            ("rl_shape8_np", "\\quad \\oursshape{}, share 0.8"), ("rl_same_np", "\\quad \\ourssame{}"),
            ("rl_mate_held_np", "\\quad \\oursheld{}"), ("rl_mate_held_shf_np", "\\quad \\oursheldshf{}"),
            ("rl_mate_held_shf_s43_np", "\\quad \\oursheldshf{}, seed 43"), ("rl_mate_nat_shf_np", "\\quad \\oursnat{}"),
            ("rl_mate_nat_shf_s43_np", "\\quad \\oursnat{}, seed 43"), ("rl_mate_rtx_shf_np", "\\quad \\oursrtx{}"),
            ("rl_mate_rtx_shf_s43_np", "\\quad \\oursrtx{}, seed 43")]
    rows = []
    for s_ in spec:
        if isinstance(s_, str):
            rows.append(s_ + " \\\\")
            continue
        m, lab = s_
        if f"{m}|all|none" not in T:
            continue
        cells = []
        for p_ in ("none", "shift5", "shift10", "swap"):
            a = T.get(f"{m}|all|{p_}")
            cells.append("--" if a is None else f"{100 * a['rate']:.1f}")
            if a is not None:
                put(f"{name}/{m}/{p_}", [a["success"], a["n"]])
        a = T.get(f"{m}|all|shift10")
        if a is not None and a.get("none_success"):
            cells.append(f"{100 * a['lost_old'] / a['none_success']:.0f}\\%")
            put(f"{name}/{m}/shift10_lost_old", [a["lost_old"], a["none_success"]])
        else:
            cells.append("--")
        a = T.get(f"{m}|all|swap")
        cells.append("--" if a is None else f"{a['grasp'].get('partner', 0)}/{a['n']}")
        if a is not None:
            put(f"{name}/{m}/swap_partner_first", [a["grasp"].get("partner", 0), a["n"]])
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    rows = [r for i, r in enumerate(rows) if not (r.startswith("\\multicolumn") and (i + 1 == len(rows) or not rows[i + 1].startswith("\\quad")))]
    return "\n".join(rows) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("l90", "novel"):
        t = extra_table(name)
        if t is not None:
            (OUT / f"{name}_table.tex").write_text(t)
    (OUT / "toy_table.tex").write_text(toy_table())
    (OUT / "gen_table.tex").write_text(gen_stats())
    (OUT / "swaps_table.tex").write_text(swaps_table())
    (OUT / "replay_table.tex").write_text(replay_table())
    (OUT / "retarget_table.tex").write_text(retarget_table())
    toy_shape_numbers()
    (OUT / "groups_table.tex").write_text(group_stats())
    rr = replay_ratio_table()
    if rr is not None:
        (OUT / "replay_ratio_table.tex").write_text(rr)
    ht = heldout_objects_table()
    if ht is not None:
        (OUT / "heldobj_table.tex").write_text(ht)
    pt = probe_table()
    if pt is not None:
        (OUT / "probe_table.tex").write_text(pt)
    mt = main_table()
    if mt is not None:
        (OUT / "main_table.tex").write_text(mt)
    pf = pairfit_table()
    if pf is not None:
        (OUT / "pairfit_table.tex").write_text(pf)
    pk = per_task_table()
    if pk is not None:
        (OUT / "pertask_table.tex").write_text(pk)
    r8_scene_task_numbers()
    first_close_numbers()
    checkpoint_numbers()
    paired_numbers()
    pairfit_numbers()
    swap_pair_shares()
    tr = RL / "toy" / "runs" / "replayability.json"  # toy/toy_replayability.py (Fig. toy d)
    if tr.exists():
        for r in json.loads(tr.read_text())["results"]:
            k = f"toy_replayability/p{r['p_dec']}_sigma{r['sigma']}"
            put(f"{k}/replay_loss", round(r["replay_loss"], 4))
            if r["behaviour"]:
                for c in ("none", "shift", "swap"):
                    put(f"{k}/held_tasks/{c}", round(100 * r["behaviour"][f"held_tasks/{c}"], 1))
    rep = json.loads((RL / "outputs" / "report" / "replayability.json").read_text())["results"]
    for k, v in rep.items():
        put(f"replayability/{k}/replay_mse", v["replay_mse"])
        put(f"replayability/{k}/per_task_mean_chunk_mse", v["per_task_mean_chunk_mse"])
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
    print(f"wrote {len(NUM)} numbers to {OUT}")


if __name__ == "__main__":
    main()
