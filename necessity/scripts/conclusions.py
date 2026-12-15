"""M3: the answers to GOAL.md section 0 -> outputs/report/conclusions.md (included in REPORT.md by report.py).
Every number is read from outputs/report/{summary,scatter,closed_loop,external_probes}.json; the wording around
them was written after looking at those numbers.

  python necessity/scripts/conclusions.py   (no jax; PYTHONPATH must contain necessity/lib)
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from nec.registry import HELD, NE, RUNS

OUT = pathlib.Path(os.environ.get("NEC_REPORT_DIR", f"{NE}/outputs/report"))
REP = pathlib.Path(NE, "outputs/report")


def m3(x: float) -> str:
    return f"{1e3 * x:+.1f}"


def ci3(c) -> str:
    return f"[{1e3 * c[0]:+.1f}, {1e3 * c[1]:+.1f}]"


def main() -> None:
    S = json.loads((OUT / "summary.json").read_text())
    SC = json.loads((OUT / "scatter.json").read_text())
    CL = json.loads((REP / "closed_loop.json").read_text())["runs"]
    EX = json.loads((REP / "external_probes.json").read_text())
    runs = S["runs"]
    keys = [k for k in RUNS if RUNS[k].kind is not None and k in runs and len(runs[k]["steps"]) == 2]
    ins = lambda k: "instr" if RUNS[k].family == "CF" else "noinstr"  # noqa: E731
    fin = lambda k: runs[k]["steps"][str(RUNS[k].steps[-1])][ins(k)]  # noqa: E731
    first = lambda k: runs[k]["steps"][str(RUNS[k].steps[0])][ins(k)]  # noqa: E731
    groups = {"CF* family (cf_a2, cf_a2_demo_siglip, cf_a2_full)": ["cf_a2_s42", "cf_a2_demo_siglip_s42", "cf_a2_full_s42"],
              "CF-R / CF-P (cf_a, cf_b)": ["cf_a_s42", "cf_b_s42"],
              "V-R, video demo, context expert as CF* (vid_a s42, s43, vid_a_ds, vid_a_robot)":
                  ["vid_a_s42", "vid_a_s43", "vid_a_ds_s42", "vid_a_robot_s42"],
              "V-P, video demo, context expert as CF-P (vid_b s42, s43, vid_b_ds, vid_b_robot)":
                  ["vid_b_s42", "vid_b_s43", "vid_b_ds_s42", "vid_b_robot_s42"]}
    L = []
    w = L.append
    w("## 8. Answers to the four questions")
    w("")
    # -- Q1 ---------------------------------------------------------------------------------------------------------
    w("### Question 1: losses with the correct, swapped and masked demo; N_swap against masking")
    w("")
    w("Last checkpoint, CF with and video models without the instruction (tables 2.1 and 2.2; 1e-3, 95% CI over query "
      "frames):")
    w("")
    w("N_none / N_swap only where the interval of N_swap excludes 0.")
    w("")
    w("| model | train L(correct) | train N_swap | rel | held L(correct) | held N_swap | rel | train N_none / N_swap | held N_none / N_swap |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for g, ks in groups.items():
        for k in ks:
            if k not in keys:
                continue
            a, b = fin(k)["train"], fin(k)["held"]
            sig = lambda x: x["ci"][0] > 0 or x["ci"][1] < 0  # noqa: E731
            rt = a["N_none"]["mean"] / a["N_swap"]["mean"] if sig(a["N_swap"]) else float("nan")
            rh = b["N_none"]["mean"] / b["N_swap"]["mean"] if sig(b["N_swap"]) else float("nan")
            w(f"| {k} | {a['L']['correct']:.4f} | {m3(a['N_swap']['mean'])} {ci3(a['N_swap']['ci'])} | "
              f"{100 * a['N_swap']['rel']:+.0f}% | {b['L']['correct']:.4f} | {m3(b['N_swap']['mean'])} "
              f"{ci3(b['N_swap']['ci'])} | {100 * b['N_swap']['rel']:+.0f}% | "
              f"{'-' if np.isnan(rt) else f'{rt:.1f}'} | {'-' if np.isnan(rh) else f'{rh:.1f}'} |")
    w("")
    pos_t = [k for k in keys if fin(k)["train"]["N_swap"]["ci"][0] > 0]
    pos_h = [k for k in keys if fin(k)["held"]["N_swap"]["ci"][0] > 0]
    neg_h = [k for k in keys if fin(k)["held"]["N_swap"]["ci"][1] < 0]
    w(f"- On the training distribution the swapped demo raises the loss (interval above 0) for {len(pos_t)} of "
      f"{len(keys)} models; the exceptions: {', '.join(k for k in keys if k not in pos_t) or 'none'}.")
    w(f"- On the held-out tasks the paired task's demo raises the loss for {len(pos_h)} of {len(keys)} models "
      f"({', '.join(pos_h)}), lowers it for {len(neg_h)} ({', '.join(neg_h) or 'none'}), and leaves it unchanged within "
      f"the interval for the rest ({', '.join(k for k in keys if k not in pos_h and k not in neg_h) or 'none'}).")
    for g, ks in groups.items():
        ks = [k for k in ks if k in keys]
        if not ks:
            continue
        t = [fin(k)["train"]["N_swap"] for k in ks]
        h = [fin(k)["held"]["N_swap"] for k in ks]
        tmin, tmax = min(x["mean"] for x in t), max(x["mean"] for x in t)
        rmin, rmax = min(100 * x["rel"] for x in t), max(100 * x["rel"] for x in t)
        held = ", ".join(m3(x["mean"]) for x in h)
        hrel = ", ".join("{:+.0f}%".format(100 * x["rel"]) for x in h)
        w(f"- {g}: train N_swap {m3(tmin)} to {m3(tmax)} (relative {rmin:+.0f}% to {rmax:+.0f}%), held {held} ({hrel}).")
    big = [k for k in keys if fin(k)["train"]["N_none"]["mean"] > fin(k)["train"]["N_swap"]["mean"]]
    w(f"- Masking against swapping: N_none is larger than N_swap on the training distribution for {len(big)} of "
      f"{len(keys)} models (not for {', '.join(k for k in keys if k not in big) or 'any'}). The masked-demo loss is "
      + ", ".join(f"{k} {fin(k)['train']['L']['none']:.3f} ({fin(k)['train']['L']['none'] / fin(k)['train']['L']['correct']:.1f}x "
                  f"L(correct))" for k in keys if fin(k)["train"]["L"]["none"] / fin(k)["train"]["L"]["correct"] > 4)
      + ". None of the models saw a masked demo in training (the demo is always present), so N_none adds the response "
        "to an out-of-distribution input to the loss of the information; it is not an estimate of the necessity, and "
        "N_swap (a real demo of another task) is the estimator to report.")
    vk = [k for k in keys if RUNS[k].family == "V"]
    w("- Video models with the instruction (table 2.3): training-distribution N_swap with / without it "
      + ", ".join(f"{k} {m3(runs[k]['steps'][str(RUNS[k].steps[-1])]['instr']['train']['N_swap']['mean'])} / "
                  f"{m3(fin(k)['train']['N_swap']['mean'])}" for k in vk)
      + "; L(correct) with / without it " + ", ".join(
          f"{runs[k]['steps'][str(RUNS[k].steps[-1])]['instr']['train']['L']['correct']:.4f} / {fin(k)['train']['L']['correct']:.4f}"
          for k in vk)
      + ".")
    li = lambda k: runs[k]["steps"][str(RUNS[k].steps[-1])]["instr"]["train"]  # noqa: E731
    same = [k for k in vk if abs(li(k)["L"]["correct"] / fin(k)["train"]["L"]["correct"] - 1) < 0.02
            and abs(li(k)["N_swap"]["mean"] - fin(k)["train"]["N_swap"]["mean"]) < 0.02 * max(abs(fin(k)["train"]["N_swap"]["mean"]), 1e-3)]
    w(f"  For {len(same)} of the {len(vk)} video models the instruction changes L(correct) and N_swap by less than 2%"
      f" (not for {', '.join(k for k in vk if k not in same)}): given a video, they hardly use the instruction, even "
      "when the video is of another task. They were trained with the instruction dropped half of the time and the "
      "video always present.")
    w("")
    # -- Q2 ---------------------------------------------------------------------------------------------------------
    w("### Question 2: step 10k against step 20k")
    w("")
    up_t = [k for k in keys if fin(k)["train"]["N_swap"]["ci"][0] > first(k)["train"]["N_swap"]["ci"][1]]
    down_t = [k for k in keys if fin(k)["train"]["N_swap"]["ci"][1] < first(k)["train"]["N_swap"]["ci"][0]]
    up_h = [k for k in keys if fin(k)["held"]["N_swap"]["ci"][0] > first(k)["held"]["N_swap"]["ci"][1]]
    down_h = [k for k in keys if fin(k)["held"]["N_swap"]["ci"][1] < first(k)["held"]["N_swap"]["ci"][0]]
    w("| model | train 10k | train 20k | held 10k | held 20k |")
    w("| --- | --- | --- | --- | --- |")
    for k in keys:
        a, b = first(k), fin(k)
        w(f"| {k} | {m3(a['train']['N_swap']['mean'])} | {m3(b['train']['N_swap']['mean'])} | "
          f"{m3(a['held']['N_swap']['mean'])} | {m3(b['held']['N_swap']['mean'])} |")
    w("")
    rat = [fin(k)["train"]["N_swap"]["mean"] / first(k)["train"]["N_swap"]["mean"] for k in up_t]
    w(f"- Training distribution: N_swap is higher at 20k than at 10k (non-overlapping intervals) for {len(up_t)} of "
      f"{len(keys)} models ({', '.join(up_t)}; 20k / 10k = {min(rat):.2f} to {max(rat):.2f}), lower for {len(down_t)} "
      f"({', '.join(down_t) or 'none'}).")
    w(f"- Held-out tasks: higher at 20k for {len(up_h)} ({', '.join(up_h) or 'none'}), lower for {len(down_h)} "
      f"({', '.join(down_h) or 'none'}), otherwise unchanged within the intervals.")
    g = EX["icl_gap_training"]["values"]
    v2 = [g[f"gap_training/v2/random/{s}"][0] for s in (1000, 2000, 5000, 10000)]
    w(f"- icl RICL-pi0.5 v2 (probe gap, random frames): {v2[0]:.4f} at 1k, {v2[1]:.4f} at 2k, {v2[2]:.4f} at 5k, "
      f"{v2[3]:.4f} at 10k, i.e. {100 * (1 - v2[3] / v2[0]):.0f}% lower at 10k than at 1k. The metrics differ (action "
      "error of a retrieval model against the flow-matching loss of a demo model), so only the direction compares: the "
      "v2 dependence decayed over training, while the training-distribution dependence of the demo models here grew "
      "from 10k to 20k; on the held-out tasks it changed little, the only significant changes being decreases.")
    w("")
    # -- Q3 ---------------------------------------------------------------------------------------------------------
    w("### Question 3: does N_swap predict c1 - c3 on the held-out tasks?")
    w("")
    st = SC.get("spearman_x_train")
    sh = SC.get("spearman_x_held")
    if st and sh:
        w(f"- Across the {st['n']} models: Spearman rho = {st['rho']:.2f} (95% CI {st['ci'][0]:.2f} to {st['ci'][1]:.2f}, "
          f"permutation p = {st['p_perm_two_sided']:.3f}) with the training-distribution N_swap, and rho = {sh['rho']:.2f} "
          f"({sh['ci'][0]:.2f} to {sh['ci'][1]:.2f}, p = {sh['p_perm_two_sided']:.3f}) with the held-out N_swap.")
        for fam, name in (("CF", "CF models"), ("V", "video models")):
            a, b = SC.get(f"spearman_x_train_{fam}"), SC.get(f"spearman_x_held_{fam}")
            if a and b:
                w(f"- Within the {name} ({a['n']}): rho = {a['rho']:.2f} ({a['ci'][0]:.2f} to {a['ci'][1]:.2f}, p = "
                  f"{a['p_perm_two_sided']:.3f}) with the training N_swap, {b['rho']:.2f} ({b['ci'][0]:.2f} to "
                  f"{b['ci'][1]:.2f}, p = {b['p_perm_two_sided']:.3f}) with the held-out N_swap.")
        pt = SC.get("spearman_per_task_held")
        if pt:
            w(f"- Per held-out task ({pt['n']} model-task pairs, not independent): rho = {pt['rho']:.2f} "
              f"({pt['ci'][0]:.2f} to {pt['ci'][1]:.2f}).")
    w("")
    pts = sorted(SC["points"], key=lambda p: -p["y"])
    if st and sh:
        byk = {p["run"]: p for p in pts}
        cf = [p for p in pts if p["family"] == "CF"]
        vv = [p for p in pts if p["family"] == "V"]
        w("Reading:")
        w("")
        none_dep = [p for p in pts if abs(p["x_train"]) < 1e-3]
        dep_pts = [p for p in pts if abs(p["x_train"]) >= 1e-3]
        w("- The two models without a dependence, "
          + ", ".join(f"{p['run']} (N_swap train {m3(p['x_train'])}, held {m3(p['x_held'])})" for p in none_dep)
          + f", have no gain (c1 - c3 = {', '.join(str(p['y']) for p in none_dep)}). The other ten, with a dependence on "
            f"the training distribution of {m3(min(p['x_train'] for p in dep_pts))} to {m3(max(p['x_train'] for p in dep_pts))}, "
            f"have c1 - c3 from {min(p['y'] for p in dep_pts)} to {max(p['y'] for p in dep_pts)}: a dependence learned "
            "on the training tasks appears to be needed for a gain, but its size does not tell how large the gain is.")
        top2 = pts[:2]
        cfa = byk.get("cf_a_s42")
        w(f"- CF models: the two largest gains, {top2[0]['run']} ({top2[0]['y']}) and {top2[1]['run']} ({top2[1]['y']}), "
          f"have training N_swap {m3(top2[0]['x_train'])} and {m3(top2[1]['x_train'])}" +
          (f"; cf_a_s42 has a larger one ({m3(cfa['x_train'])}, held {m3(cfa['x_held'])}) but gains only {cfa['y']}: "
           f"with the correct demo it succeeds in {CL['cf_a_s42']['c1']['tasks']['S1']['success']} and "
           f"{CL['cf_a_s42']['c1']['tasks']['S2']['success']} of 50 episodes on S1 and S2 (c1 total "
           f"{CL['cf_a_s42']['c1_total']}), so its demo dependence comes without the ability to carry out the new "
           "task." if cfa else ".")
          + (" Within the CF models (4 points) neither N_swap orders the gains (rho "
             f"{SC['spearman_x_train_CF']['rho']:.2f} and {SC['spearman_x_held_CF']['rho']:.2f})." if SC.get("spearman_x_train_CF") else ""))
        top_v = max(vv, key=lambda p: p["x_train"])
        best_v = max(vv, key=lambda p: p["y"])
        worst_v = min(vv, key=lambda p: p["y"])
        w(f"- Video models: the training-distribution N_swap does not order the gains (rho "
          f"{SC['spearman_x_train_V']['rho']:.2f}); the largest one, {top_v['run']} ({m3(top_v['x_train'])}), goes with "
          f"c1 - c3 = {top_v['y']}. Their training-distribution dependence sits in the tasks whose scene is shared "
          "(section 5): it is the task identity read from the video where the scene is ambiguous, and it does not "
          f"carry over to new tasks. The held-out N_swap does order them (rho {SC['spearman_x_held_V']['rho']:.2f}): "
          f"{best_v['run']}, the video model with the largest gain ({best_v['y']}; the next is "
          f"{sorted((p['y'] for p in vv), reverse=True)[1]}), has the largest held-out N_swap "
          f"({m3(best_v['x_held'])}), and {worst_v['run']}, the one that does better with the paired task's video "
          f"(c1 - c3 = {worst_v['y']}), has the most negative ({m3(worst_v['x_held'])}).")
        w("- The held-out N_swap is measured on the held-out tasks themselves, with the same demos as the closed loop, so "
          "it is an offline proxy of c1 - c3 rather than a prediction from the training data: it needs recorded "
          "demonstrations of the new tasks, but no rollouts.")
        crit = "above" if st["rho"] > 0.6 else "below"
        w(f"- Against the E0.1 criterion of the plan (Spearman rho > 0.6 supports H1): with the training-distribution "
          f"N_swap rho is {st['rho']:.2f}, {crit} 0.6, and its 95% interval ({st['ci'][0]:.2f} to {st['ci'][1]:.2f}, "
          f"{st['n']} models) includes 0, so these models do not support the claim that the necessity measured on the "
          f"training distribution predicts the gain on new tasks. With the held-out N_swap rho is {sh['rho']:.2f} "
          f"({sh['ci'][0]:.2f} to {sh['ci'][1]:.2f}).")
        w("")
    # -- same scene ---------------------------------------------------------------------------------------------------
    w("### Same-scene against random swap: dependence on which task, or on the content of the demo?")
    w("")
    rows = []
    for k in keys:
        a = fin(k)["train"]
        if "scene_minus_random" not in a:
            continue
        rows.append((k, a["N_swap_random_scene_subset"], a["N_swap_scene"], a["scene_minus_random"],
                     a["N_swap_random_unique_scene"]))
    # a material dependence: the random swap raises the loss on these frames (interval above 0) by more than 5%
    dep = [r for r in rows if r[1]["ci"][0] > 0 and r[1]["rel"] > 0.05]
    more = [r for r in dep if r[3]["ci"][0] > 0]
    exc = [r for r in dep if r not in more]
    exc_txt = "; ".join("for {} the difference is {} {}".format(r[0], m3(r[3]["mean"]), ci3(r[3]["ci"])) for r in exc)
    w(f"- On the 960 frames of the same-scene tasks, the demo of another task in the same scene raises the loss more "
      f"than a random other-task demo for {len(more)} of the {len(dep)} models whose random swap raises the loss there "
      f"by more than 5% (difference {m3(min(r[3]['mean'] for r in more))} to {m3(max(r[3]['mean'] for r in more))}; "
      f"table 5)" + (f"; {exc_txt}" if exc else "")
      + f". The other models, {', '.join(r[0] for r in rows if r not in dep)}, hardly depend on the demo. A wrong "
        "demo that shows the current scene misleads more than one that shows another scene; a reading consistent "
        "with this is that the models take the task from the demo and partly discount a demo whose scene does not "
        "match the observation.")
    vrow = [r for r in dep if RUNS[r[0]].family == "V"]
    crow = [r for r in dep if RUNS[r[0]].family == "CF"]
    if vrow:
        vr = [r[4]["mean"] / r[1]["mean"] for r in vrow]
        w("- Video models: random swap on the same-scene tasks " + ", ".join(f"{r[0]} {m3(r[1]['mean'])}" for r in vrow)
          + "; on the other 24 tasks, whose scene identifies the task, " + ", ".join(f"{m3(r[4]['mean'])}" for r in vrow)
          + f" ({100 * min(vr):.0f}% to {100 * max(vr):.0f}% of the same-scene value). Their dependence is about which "
            "task to do, and it is mostly where the observation cannot tell which task it is.")
    if crow:
        ratios = [r[4]["mean"] / r[1]["mean"] for r in crow]
        w("- CF models with a dependence (robot demo with states and actions, with the instruction): on the other 24 "
          "tasks " + ", ".join(f"{r[0]} {m3(r[4]['mean'])}" for r in crow)
          + f", i.e. {100 * min(ratios):.0f}% to {100 * max(ratios):.0f}% of their value on the same-scene tasks. Even "
            "where scene and instruction fix the task, a demo of another task raises the loss a lot, so these models "
            "also read the content of the demo (its trajectory), not only which task it shows.")
    w("")
    # -- Q4 ---------------------------------------------------------------------------------------------------------
    w("### Question 4: B0 on the same frames (reference for N_pair)")
    w("")
    b0 = S["b0"]
    w("- L_B0: " + "; ".join(f"step {s}: train {v['train']['L']:.4f}, held {v['held']['L']:.4f}" for s, v in b0.items())
      + ". B0's loss on the held-out tasks rises with training while it falls on the training distribution; the demo "
        "models' held-out L(correct) also rises from 10k to 20k for "
      + f"{sum(fin(k)['held']['L']['correct'] > first(k)['held']['L']['correct'] for k in keys)} of {len(keys)} models "
        "(table 2.2), so the comparison depends on the checkpoint.")
    rows = []
    for k in keys:
        ref = S["pair_ref"][k][str(RUNS[k].steps[-1])]
        a, b = ref.get(f"b0_20000__{ins(k)}__train"), ref.get(f"b0_20000__{ins(k)}__held")
        if a and b:
            rows.append((k, a, b))
    w("- L_B0(20000) - L_model(correct) at 19999 (1e-3): " + "; ".join(
        f"{k} train {m3(a['mean'])}, held {m3(b['mean'])}" for k, a, b in rows) + ".")
    n_tneg = sum(a["ci"][1] < 0 for _, a, _ in rows)
    n_hpos = sum(b["ci"][0] > 0 for _, _, b in rows)
    w(f"- B0 has the lower loss on the training distribution for {n_tneg} of {len(rows)} models and the higher loss on "
      f"the held-out tasks for {n_hpos} of {len(rows)}.")
    rows29 = []
    for k in keys:
        ref = S["pair_ref"][k][str(RUNS[k].steps[-1])]
        a, b = ref.get(f"b0_29999__{ins(k)}__train"), ref.get(f"b0_29999__{ins(k)}__held")
        if a and b:
            rows29.append((k, a, b))
    w("- Against B0's last checkpoint (29999) instead: " + "; ".join(
        f"{k} train {m3(a['mean'])}, held {m3(b['mean'])}" for k, a, b in rows29) + ".")
    w("- These differences are not N_pair. B0 differs from every demo model in more than the demo input: it fine-tunes "
      "all of pi0.5 (Gemma 2B, the whole Gemma-300M action expert and SigLIP), while the demo models keep the action "
      "expert frozen with LoRA (except cf_a2_full) and train the context expert and the demo encoders; B0 runs a "
      "30k-step cosine schedule, so its 20000 checkpoint is two thirds into the schedule while the demo models' 19999 "
      "is at the end of theirs; and its prefix has no demo tokens. A negative difference on the training distribution "
      "therefore does not show that the demo is useless there, and a positive one on the held-out tasks mixes the "
      "value of the demo with the different recipe. The real N_pair needs a demo model and the same model with the "
      "demo removed, trained with one recipe (the ablation planned for A, GOAL.md 8).")
    w("")
    (OUT / "conclusions.md").write_text("\n".join(L) + "\n")
    # -- summary at the top of the report ------------------------------------------------------------------------
    T = ["## Summary", ""]
    cfdep = [k for k in keys if RUNS[k].family == "CF" and fin(k)["train"]["N_swap"]["rel"] > 0.05]
    vdep = [k for k in keys if RUNS[k].family == "V" and fin(k)["train"]["N_swap"]["rel"] > 0.05]
    nodep = [k for k in keys if fin(k)["train"]["N_swap"]["rel"] <= 0.05]
    rng = lambda ks, sp, f: (min(f(fin(k)[sp]) for k in ks), max(f(fin(k)[sp]) for k in ks))  # noqa: E731
    a1, a2 = rng(cfdep, "train", lambda x: x["N_swap"]["mean"])
    r1, r2 = rng(cfdep, "train", lambda x: x["N_swap"]["rel"])
    b1, b2 = rng(vdep, "train", lambda x: x["N_swap"]["mean"])
    q1, q2 = rng(vdep, "train", lambda x: x["N_swap"]["rel"])
    h1, h2 = rng(cfdep, "held", lambda x: x["N_swap"]["mean"])
    v1, v2_ = rng([k for k in keys if RUNS[k].family == "V"], "held", lambda x: x["N_swap"]["mean"])
    mx = max(keys, key=lambda k: fin(k)["train"]["L"]["none"] / fin(k)["train"]["L"]["correct"])
    T.append(f"- **Question 1.** On the training distribution a demo of another task raises the loss of {len(pos_t)} of "
             f"the {len(keys)} demo models. N_swap is near zero for {' and '.join(nodep)}; it is {m3(b1)} to {m3(b2)} (1e-3; "
             f"{100 * q1:.0f}% to {100 * q2:.0f}% of L(correct)) for the other video models and {m3(a1)} to {m3(a2)} "
             f"({100 * r1:.0f}% to {100 * r2:.0f}%) for {', '.join(cfdep)}. On the held-out tasks the CF models with a "
             f"dependence keep N_swap {m3(h1)} to {m3(h2)}, while the video models stay between {m3(v1)} and {m3(v2_)}. "
             f"Masking the demo is out of the training distribution and overstates the dependence (up to "
             f"{fin(mx)['train']['L']['none'] / fin(mx)['train']['L']['correct']:.1f}x L(correct), {mx}).")
    T.append(f"- **Question 2.** From 10k to 20k the training-distribution N_swap grows for {len(up_t)} of {len(keys)} "
             f"models (20k / 10k = {min(rat):.2f} to {max(rat):.2f}) and the held-out one changes little; the icl v2 "
             "dependence decayed over training instead.")
    if st and sh:
        T.append(f"- **Question 3.** The training-distribution N_swap does not predict c1 - c3: Spearman rho = "
                 f"{st['rho']:.2f} (95% CI {st['ci'][0]:.2f} to {st['ci'][1]:.2f}, {st['n']} models), below the plan's 0.6, "
                 f"and {SC['spearman_x_train_V']['rho']:.2f} within the video models. The two models without a dependence "
                 "have no gain, but among the others its size does not order the gains. The held-out N_swap does "
                 f"(rho = {sh['rho']:.2f}, {sh['ci'][0]:.2f} to {sh['ci'][1]:.2f}), as an offline proxy that needs demos of "
                 "the new tasks.")
    T.append(f"- **Same-scene against random swap.** A wrong demo from the same scene hurts more than one from another "
             f"scene ({len(more)} of {len(dep)} models with a dependence). The video models' dependence is about which "
             "task to do and sits in the tasks whose scene is shared; the CF models also read the demo's trajectory "
             "where the task is already clear.")
    T.append(f"- **Question 4.** B0 (no demo input, other recipe) has a lower loss than every demo model on the training "
             f"distribution ({n_tneg} of {len(rows)}) and a higher one than {n_hpos} of {len(rows)} on the held-out "
             "tasks (B0 at step 20000). This is a reference, not N_pair.")
    (OUT / "summary_top.md").write_text("\n".join(T) + "\n")
    print(f"wrote {OUT / 'conclusions.md'}")


if __name__ == "__main__":
    main()
