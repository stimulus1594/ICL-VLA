"""M1 checks of the frame mapping and the stage labels (GOAL.md 4.3, M1):

  python -m psr.m1_checks      # outputs/m1/stage_checks.json, outputs/m1/figures/stage_<suite>_<ep>.png, boundary sheets

1. Recorded (HDF5 states at the mapped frames; the labels used for training and the library) vs replay (OpenVLA's
   regeneration redone live, StepLabeler after every env.step = what the closed-loop adapter reads): agreement of the
   stage sequence per frame, overall / away from transitions / within +-3 frames of a transition of either source
   (the uncertain boundary frames), and the transition offsets.
2. Cross-check with the old offline labels (embodied_icl outputs/subtasks/libero_raw: StepLabeler with future
   information, "settled" goal times), mapped to LeRobot frames through the frame map: offset of our causal
   GRASP -> PLACE and PLACE -> next transitions from the old boundaries. Cross-check only.
3. Fixed figures: per suite the library position-0 episode of its first 5 training tasks (by task_index): actions,
   gripper command, grasp / goal / articulation signals, both stage sequences with the transition frame numbers, old
   boundaries; a sheet of the frames just before / after each transition.
"""

from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

from psr import consts as C
from psr import episodes as E
from psr import library as L

OUT = C.OUT / "m1"
NEAR = 3


def transitions(slots: np.ndarray) -> list[tuple[int, int, int]]:
    return [(t, int(slots[t - 1]), int(slots[t])) for t in range(1, len(slots)) if slots[t] != slots[t - 1]]


def old_labels() -> dict:
    """(suite, hdf5 demo key, task name) -> old subtasks (HDF5 indices)."""
    out = {}
    for suite in C.SUITES:
        for f in (C.LABELS / suite).glob("*.json"):
            d = json.load(open(f))
            out[(suite, d["task"])] = d["demos"]
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps = E.load()
    rows = E.by_lerobot()
    st = np.load(C.PSR_DATA / "stages.npz")
    off = {int(e): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, e in enumerate(st["episodes"])}
    fm = np.load(C.PSR_DATA / "framemap.npz")
    fmo = {int(e): (int(fm["offsets"][i]), int(fm["offsets"][i + 1])) for i, e in enumerate(fm["episodes"])}
    plans = {int(k): v for k, v in json.load(open(C.PSR_DATA / "plans.json"))["plans"].items()}
    sigrep = {r["lerobot_episode"]: r for r in json.load(open(C.PSR_DATA / "signals_report.json"))["episodes"]}
    olds = old_labels()
    agree = collections.Counter()
    near_agree = collections.Counter()
    far_agree = collections.Counter()
    trans_off = []
    by_split = collections.defaultdict(lambda: [0, 0])
    good_replay = collections.Counter()
    old_off = collections.defaultdict(list)
    for r in eps:
        le = r["lerobot_episode"]
        a, b = off[le]
        rec, rep = st["slots"][a:b], st["slots_replay"][a:b]
        T = len(rec)
        eq = rec == rep
        near = np.zeros(T, bool)
        for t, _, _ in transitions(rec) + transitions(rep):
            near[max(0, t - NEAR):t + NEAR + 1] = True
        agree["frames"] += T
        agree["equal"] += int(eq.sum())
        near_agree["frames"] += int(near.sum())
        near_agree["equal"] += int(eq[near].sum())
        far_agree["frames"] += int((~near).sum())
        far_agree["equal"] += int(eq[~near].sum())
        by_split[r["split"]][0] += T
        by_split[r["split"]][1] += int(eq.sum())
        sr = sigrep[le]
        if sr["replay_done"] and sr["replay_eef_dist_max"] < 0.01:
            good_replay["frames"] += T
            good_replay["equal"] += int(eq.sum())
        tr1, tr2 = transitions(rec), transitions(rep)
        for t, x, y in tr1:
            m = [t2 for t2, x2, y2 in tr2 if (x2, y2) == (x, y)]
            if m:
                trans_off.append(min(m, key=lambda t2: abs(t2 - t)) - t)
        # old labels (HDF5 index -> LeRobot frame: first f with h[f] >= index)
        task_name = r["hdf5_file"].removesuffix("_demo.hdf5")
        od = olds.get((r["suite"], task_name), {}).get(r["demo_key"])
        if od:
            h = fm["h"][fmo[le][0]:fmo[le][1]]
            to_f = lambda e: int(np.searchsorted(h, e))  # noqa: E731
            ops = plans[r["task_index"]]["ops"]
            for t, x, y in tr1:
                if x >= len(ops):
                    continue
                if ops[x]["stage_type"] == "GRASP" and y < len(ops) and ops[y]["stage_type"] == "PLACE":
                    obj = ops[x]["obj"]
                    cands = [s for s in od["subtasks"] if s["name"] == f"grasp {obj}"]
                    if cands:
                        old_off["grasp_confirm_minus_old_grasp_end"].append(t - to_f(cands[0]["end"]))
                elif ops[x]["stage_type"] != "GRASP":
                    nm = " ".join([ops[x]["stage_type"].lower(), ops[x]["obj"]])
                    cands = [s for s in od["subtasks"] if s["source"] in ("goal", "implicit") and s["name"].split()[1] == ops[x]["obj"]]
                    if cands:
                        old_off[f"{ops[x]['stage_type'].lower()}_confirm_minus_old_settle"].append(t - to_f(cands[0]["end"]))
    pct = lambda v: {"n": len(v), "median": float(np.median(v)) if v else None,  # noqa: E731
                     "p10": float(np.percentile(v, 10)) if v else None, "p90": float(np.percentile(v, 90)) if v else None,
                     "abs_le_3": float(np.mean(np.abs(v) <= 3)) if v else None}
    fmrep = json.load(open(C.PSR_DATA / "framemap_report.json"))
    srep = json.load(open(C.PSR_DATA / "stages_report.json"))
    res = {
        "framemap": {k: fmrep[k] for k in ("num_episodes", "methods", "coverage_frames", "total_frames", "episodes_with_noops",
                                           "noops_total", "action_max_abs_diff", "all_monotone", "manifest_sha_matches_f32",
                                           "failed")},
        "framemap_ee_dist_lerobot_vs_hdf5_obs": {"median_of_medians": fmrep["ee_dist_median_of_medians"],
                                                 "p99_of_max": fmrep["ee_dist_max_p99_over_episodes"],
                                                 "max": fmrep["ee_dist_max_overall"]},
        "explanation_of_deviation": "LeRobot states come from OpenVLA's replay of the HDF5 actions (10 settle steps, no-ops "
                                    "skipped); obs/ee_pos are the original recording one control step earlier. The replay "
                                    "redone here tracks LeRobot to a median 0.5 mm (signals_report.json); 88 replays do not "
                                    "reach the goal (replay divergence).",
        "stage_agreement_recorded_vs_replay": agree["equal"] / agree["frames"],
        "stage_agreement_near_transitions": near_agree["equal"] / max(1, near_agree["frames"]),
        "uncertain_boundary_frames": near_agree["frames"], "frames": agree["frames"],
        "stage_agreement_away_from_transitions": far_agree["equal"] / max(1, far_agree["frames"]),
        "stage_agreement_good_replays": good_replay["equal"] / max(1, good_replay["frames"]),
        "good_replay_frames": good_replay["frames"],
        "stage_agreement_by_split": {k: v[1] / v[0] for k, v in by_split.items()},
        "transition_offset_replay_minus_recorded": pct(trans_off),
        "old_label_offsets": {k: pct(v) for k, v in old_off.items()},
        "reached_done": srep["reached_done"], "not_reached_done": srep["not_reached_done"],
        "episodes_with_fallback": srep["episodes_with_fallback"], "episodes_out_of_order": srep["episodes_out_of_order"],
        "episodes_place_without_grasp": srep["episodes_place_without_grasp"],
        "plans": {k: {"share": v.get("share"), "sequences": v.get("sequences"), "implicit": v.get("implicit"),
                      "pushed": v.get("pushed_objects"), "goal_true_at_first_frame": v.get("goal_true_at_first_frame")}
                  for k, v in plans.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    # figures
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    tasks = json.load(open(C.PSR_DATA / "signals" / "tasks.json"))
    chosen = []
    for suite in C.SUITES:
        tis = sorted({r["task_index"] for r in eps if r["suite"] == suite and r["role"] == "train"})[:5]
        chosen += [next(r for r in eps if r["task_index"] == ti and r["position"] == 0) for ti in tis]
    res["figure_episodes"] = [(r["suite"], r["task_index"], r["lerobot_episode"]) for r in chosen]
    cmap = plt.get_cmap("tab10")
    for r in chosen:
        le = r["lerobot_episode"]
        a, b = off[le]
        rec, rep = st["slots"][a:b], st["slots_replay"][a:b]
        sig = np.load(C.PSR_DATA / "signals" / f"ep_{le:04d}.npz")
        act = np.load(f"{r['dir']}/actions.npy")
        info = tasks[str(r["task_index"])]
        ops = plans[r["task_index"]]["ops"]
        T = len(rec)
        fig, ax = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 0.8, 1.6, 1.0]})
        for k in range(6):
            ax[0].plot(act[:, k], lw=0.9, label=["x", "y", "z", "rx", "ry", "rz"][k])
        ax[0].set_ylabel("action")
        ax[0].legend(ncol=6, fontsize=7, loc="upper right")
        ax[1].step(np.arange(T), act[:, 6] > 0, where="post", color="k")
        ax[1].set_yticks([0, 1], ["open", "close"])
        ax[1].set_ylabel("gripper cmd")
        lines = [(f"grasp {o}", sig["grasps"][:, j]) for j, o in enumerate(info["moved"])]
        lines += [(" ".join(g), sig["preds"][:, i]) for i, g in enumerate(info["goal"])]
        lines += [(" ".join(x) + " (aux)", sig["aux"][:, i]) for i, x in enumerate(info["aux"])
                  if sig["aux"][:, i].any() and not sig["aux"][:, i].all()]
        for i, (nm, v) in enumerate(lines[:8]):
            ax[2].fill_between(np.arange(T), i, i + 0.8 * v, step="post", alpha=0.8, color=cmap(i % 10))
            ax[2].text(T + 1, i + 0.2, nm[:38], fontsize=7, va="bottom")
        ax[2].set_yticks([])
        ax[2].set_ylabel("signals")
        for row, sl, lab in ((1, rec, "recorded"), (0, rep, "replay")):
            for s0, s1, slot in L.intervals(sl):
                ax[3].fill_between([s0, s1], row, row + 0.8, color=cmap(slot % 10), alpha=0.85)
                if s1 - s0 > 6:
                    name = "DONE" if slot >= len(ops) else ops[slot]["stage_type"]
                    ax[3].text((s0 + s1) / 2, row + 0.4, name, ha="center", va="center", fontsize=7)
            for t, _, _ in transitions(sl):
                ax[3].text(t, row + 0.85, str(t), fontsize=6, ha="center")
            ax[3].text(-2, row + 0.4, lab, ha="right", va="center", fontsize=7)
        ax[3].set_yticks([])
        ax[3].set_xlabel("LeRobot frame")
        task_name = r["hdf5_file"].removesuffix("_demo.hdf5")
        od = olds.get((r["suite"], task_name), {}).get(r["demo_key"])
        if od:
            h = fm["h"][fmo[le][0]:fmo[le][1]]
            for s in od["subtasks"]:
                for a_ in ax:
                    a_.axvline(int(np.searchsorted(h, s["end"])), color="gray", ls=":", lw=0.8)
        fig.suptitle(f"{r['suite']} task {r['task_index']} ({r['instruction'][:70]}), LeRobot episode {le} "
                     f"(library pos 0); dotted: old offline labels", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"stage_{r['suite']}_{le:04d}.png", dpi=110)
        plt.close(fig)
        # boundary sheet: frames t-1 and t+2 of every recorded transition
        top = np.load(f"{r['dir']}/top_image.npy", mmap_mode="r")
        tr = transitions(rec)
        if tr:
            fig, axs = plt.subplots(2, len(tr), figsize=(2.6 * len(tr), 5.4), squeeze=False)
            for j, (t, x, y) in enumerate(tr):
                for i, f in enumerate((max(0, t - 1), min(T - 1, t + 2))):
                    axs[i, j].imshow(np.asarray(top[f]))
                    axs[i, j].set_axis_off()
                    nx = "DONE" if x >= len(ops) else ops[x]["stage_type"]
                    ny = "DONE" if y >= len(ops) else ops[y]["stage_type"]
                    axs[i, j].set_title(f"f={f} {nx if i == 0 else ny}", fontsize=8)
            fig.suptitle(f"episode {le}: top frame before (row 1) / after (row 2) each stage transition", fontsize=9)
            fig.tight_layout()
            fig.savefig(fig_dir / f"boundary_{r['suite']}_{le:04d}.png", dpi=90)
            plt.close(fig)
    json.dump(res, open(OUT / "stage_checks.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("plans",)}, indent=1)[:4000])


if __name__ == "__main__":
    main()
