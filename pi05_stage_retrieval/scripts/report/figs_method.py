"""Method figures of the report (GOAL.md M5 items 1-5) from the frozen data (no evaluation results needed).

  python scripts/report/figs_method.py      # outputs/report/figures/{flow,splits,query,pool,probe}.png, figs_method.json

Fixed selection rules (not chosen by results):
  query example: TO2 (LeRobot task 21), its first policy episode (position 17), 10 frames before its first
  GRASP -> PLACE transition; K's top-3 and R's 3 draws of that precomputed training query.
  split / segment example: the same episode's library counterpart, TO2 library position 0.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import style  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
sys.path.insert(0, f"{PSR}/code")
from psr import consts as C  # noqa: E402
from psr import episodes as E  # noqa: E402
from psr import library as L  # noqa: E402

FIG = f"{PSR}/outputs/report/figures"
STAGE_COL = {"GRASP": "#4C78A8", "PLACE": "#F58518", "OPEN": "#54A24B", "CLOSE": "#B279A2", "TURN_ON": "#E45756",
             "TURN_OFF": "#9D755D", "DONE": "#BAB0AC"}
NUM = {}


def box(ax, x, y, w, h, text, fc="#EEF2F7", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.0, color="#333"))


def fig_flow():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.text(0.1, 5.1, "G: global demonstration (CF* layout)", fontsize=10, weight="bold")
    box(ax, 0.1, 3.6, 2.2, 1.0, "one whole demonstration\nof the task (smallest\nallowed episode)")
    box(ax, 2.8, 3.6, 2.4, 1.0, "uniform 8 frames x 2 cams\n128 states, 128 actions")
    box(ax, 5.7, 3.6, 2.2, 1.0, "Perceivers -> 128 tokens\n(KV cached once per task)")
    box(ax, 8.4, 3.6, 3.4, 1.0, "pi0.5 flow-matching action expert\nprompt: Task + Subtask\n50-step chunk, execute 5")
    for x0, x1 in ((2.3, 2.8), (5.2, 5.7), (7.9, 8.4)):
        arrow(ax, x0, 4.1, x1, 4.1)
    ax.text(0.1, 2.9, "R / K: stage-conditioned micro-demonstration library (this task)", fontsize=10, weight="bold")
    box(ax, 0.1, 1.2, 2.2, 1.3, "library entries: every 5\nframes of every stage\ninterval (start frame,\nstate, next 25 actions)", fc="#FFF4E5")
    box(ax, 2.8, 1.2, 2.4, 1.3, "known stage (simulator)\n-> stage_type hard filter\n(candidates of the same\nstage, any task)", fc="#FFF4E5")
    box(ax, 5.7, 1.2, 2.2, 1.3, "K: frozen RD-Encoder\ncosine top-3 of the\ncurrent observation\nR: 3 random candidates", fc="#FFF4E5")
    box(ax, 8.4, 1.2, 3.4, 1.3, "3 slots -> MicroPerceivers (slot id,\nstep 0-24) -> 128 tokens; KV\nrecomputed at EVERY query (5 steps)\nsame action expert and prompt", fc="#FFF4E5")
    for x0, x1 in ((2.3, 2.8), (5.2, 5.7), (7.9, 8.4)):
        arrow(ax, x0, 1.85, x1, 1.85)
    ax.text(0.1, 0.4, "B: same prompt (Task + Subtask), micro layout with every slot empty (no demonstration).  "
                      "All four: same queries, init (pi05_base), steps, noise; loss = flow matching on the 7 action dims.",
            fontsize=8.5)
    fig.savefig(f"{FIG}/flow.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_splits():
    eps = E.load()
    st = np.load(f"{PSR}/data/stages.npz")
    off = {int(e): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, e in enumerate(st["episodes"])}
    plans = {int(k): v for k, v in json.load(open(f"{PSR}/data/plans.json"))["plans"].items()}
    fig = plt.figure(figsize=(13, 7.2))
    ax = fig.add_axes([0.06, 0.55, 0.9, 0.4])
    tis = sorted({r["task_index"] for r in eps})
    cols = {"library": "#4C78A8", "retrieval_probe": "#72B7B2", "val": "#EECA3B", "policy": "#F58518", "held_out": "#E45756"}
    bottom = np.zeros(len(tis))
    for s, c in cols.items():
        v = np.array([sum(r["split"] == s for r in eps if r["task_index"] == t) for t in tis])
        ax.bar(range(len(tis)), v, bottom=bottom, color=c, label=s, width=0.85)
        bottom += v
    ax.set_xticks(range(len(tis)), [f"{t}" for t in tis], fontsize=7)
    ax.set_ylabel("episodes")
    ax.set_xlabel("LeRobot task_index (25, 28, 35, 36 = O1, O2, S1, S2 held out)")
    ax.legend(ncol=5, fontsize=8, loc="upper right")
    ax.set_title("episode split per task (positions after sorting by episode_index: 0-9 library, 10-14 probe, 15-16 val, 17+ policy)",
                 fontsize=9)
    r = next(x for x in eps if x["task_index"] == 21 and x["position"] == 0)
    le = r["lerobot_episode"]
    sl = st["slots"][off[le][0]:off[le][1]]
    ops = plans[21]["ops"]
    ent = json.load(open(f"{PSR}/data/library/entries.json"))["entries"]
    mine = [e for e in ent if e["lerobot_episode"] == le]
    ax2 = fig.add_axes([0.06, 0.08, 0.9, 0.33])
    act = np.load(f"{r['dir']}/actions.npy")
    for a, b, s in L.intervals(sl):
        name = "DONE" if s >= len(ops) else ops[s]["stage_type"]
        ax2.axvspan(a, b, color=STAGE_COL[name], alpha=0.25)
        ax2.text((a + b) / 2, 1.08, f"{name}\n[{a}, {b})", ha="center", fontsize=8)
    ax2.plot(act[:, 2], color="#333", lw=0.8, label="action z")
    ax2.step(np.arange(len(act)), (act[:, 6] > 0) * 0.8 - 0.4, where="post", color="k", lw=1.2, label="gripper (close up)")
    for e in mine:
        y = -0.75 - 0.12 * (e["start_frame"] // 5 % 3)
        ax2.plot([e["start_frame"], e["start_frame"] + e["real_action_length"]], [y, y],
                 color=STAGE_COL[e["stage_type"]], lw=2.5 if not e["crosses_stage_boundary"] else 1.2,
                 ls="-" if not e["crosses_stage_boundary"] else "--")
    ax2.set_ylim(-1.2, 1.35)
    ax2.set_xlim(0, len(sl))
    ax2.set_xlabel("frame")
    ax2.set_title(f"TO2 library episode {le}: causal stage intervals and its {len(mine)} entries (one bar per entry: "
                  f"start frame + 25 actions; dashed = crosses the stage boundary)", fontsize=9)
    ax2.legend(fontsize=7, loc="upper right")
    fig.savefig(f"{FIG}/splits.png", dpi=110)
    plt.close(fig)
    NUM["split_example_episode"] = le
    NUM["split_example_entries"] = len(mine)
    NUM["split_example_intervals"] = [(a, b, "DONE" if s >= len(ops) else ops[s]["stage_type"]) for a, b, s in L.intervals(sl)]


def fig_query():
    eps = E.load()
    rows = E.by_lerobot()
    q = np.load(f"{PSR}/data/queries/policy_queries.npy")
    texts = json.load(open(f"{PSR}/data/queries/policy_queries.json"))["texts"]
    st = np.load(f"{PSR}/data/stages.npz")
    off = {int(e): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, e in enumerate(st["episodes"])}
    r = next(x for x in eps if x["task_index"] == 21 and x["position"] == 17)
    le = r["lerobot_episode"]
    sl = st["slots"][off[le][0]:off[le][1]]
    t_switch = int(np.flatnonzero(np.diff(sl) != 0)[0] + 1)
    f = t_switch - 10
    i = int(np.flatnonzero((q[:, 2] == le) & (q[:, 3] == f))[0])
    K = np.load(f"{PSR}/data/retrieval/policy_K.npy")[i]
    Ks = np.load(f"{PSR}/data/retrieval/policy_K_sims.npy")[i]
    R = np.load(f"{PSR}/data/retrieval/policy_R.npy")[i]
    ent = json.load(open(f"{PSR}/data/library/entries.json"))["entries"]
    sys.path.insert(0, f"{PSR}/code")
    from psr import rd

    stats = json.load(open(C.ENC_STATS))
    fig, axs = plt.subplots(7, 4, figsize=(13, 15.5), gridspec_kw={"height_ratios": [3, 3, 1.3, 3, 3, 1.3, 0.2], "hspace": 0.55})
    for a in axs.ravel():
        a.set_axis_off()

    def show(col, row0, le_, s, title, acts):
        top = np.load(f"{rows[le_]['dir']}/top_image.npy", mmap_mode="r")[s]
        wr = np.load(f"{rows[le_]['dir']}/wrist_image.npy", mmap_mode="r")[s]
        axs[row0, col].imshow(top)
        axs[row0, col].set_title(title, fontsize=8)
        axs[row0 + 1, col].imshow(wr)
        a = axs[row0 + 2, col]
        a.set_axis_on()
        a.imshow(acts.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        a.set_yticks(range(7), ["x", "y", "z", "rx", "ry", "rz", "g"], fontsize=6)
        a.set_xticks([0, 12, 24], ["0", "12", "24"], fontsize=6)

    acts_q = np.load(f"{r['dir']}/actions.npy")
    fut, _ = L.seg_actions(acts_q, f)
    st_q = np.load(f"{r['dir']}/state.npy")[f]
    show(0, 0, le, f, f"QUERY ep {le} frame {f}\nSubtask: {texts[i]}\nState: {rd.state_to_text(st_q, stats)}", fut)
    for k, sid in enumerate(K):
        e = ent[int(sid)]
        a, _ = L.seg_actions(np.load(f"{rows[e['lerobot_episode']]['dir']}/actions.npy"), e["start_frame"])
        show(k + 1, 0, e["lerobot_episode"], e["start_frame"],
             f"K top-{k + 1} cos {Ks[k]:.3f}\ntask {e['task_index']} ep {e['lerobot_episode']} start {e['start_frame']}\n"
             f"{e['stage_type']}: {e['subtask_text'][:34]}", a)
    for k, sid in enumerate(R):
        e = ent[int(sid)]
        a, _ = L.seg_actions(np.load(f"{rows[e['lerobot_episode']]['dir']}/actions.npy"), e["start_frame"])
        show(k + 1, 3, e["lerobot_episode"], e["start_frame"],
             f"R draw {k + 1}\ntask {e['task_index']} ep {e['lerobot_episode']} start {e['start_frame']}\n"
             f"{e['stage_type']}: {e['subtask_text'][:34]}", a)
    axs[3, 0].text(0.0, 0.5, "Rows 1-3: K's top-3 (top image, wrist image,\n25 actions, colour = value).\n"
                   "Rows 4-6: R's 3 random entries of the same\ncandidate set (same stage_type, any task).\n"
                   f"Query: 10 frames before the first GRASP->PLACE\ntransition (frame {t_switch}) of TO2 policy\n"
                   "episode at position 17 (fixed rule).", fontsize=9, va="center")
    fig.savefig(f"{FIG}/query.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    NUM["query_example"] = {"episode": le, "frame": f, "switch": t_switch, "query_index": i, "subtask": texts[i],
                            "K": [int(x) for x in K], "K_sims": [float(x) for x in Ks], "R": [int(x) for x in R],
                            "K_src": [(ent[int(x)]["task_index"], ent[int(x)]["lerobot_episode"], ent[int(x)]["start_frame"]) for x in K],
                            "R_src": [(ent[int(x)]["task_index"], ent[int(x)]["lerobot_episode"], ent[int(x)]["start_frame"]) for x in R]}


def fig_pool():
    ent = dict(np.load(f"{PSR}/data/library/entries.npz"))
    lib = ~ent["is_support"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    st_names = [s for s in C.STAGE_TYPES if s != "TURN_OFF"]
    v = [int((lib & (ent["stage_type"] == C.STAGE_ID[s])).sum()) for s in st_names]
    axs[0].bar(st_names, v, color=[STAGE_COL[s] for s in st_names])
    for x, y in enumerate(v):
        axs[0].text(x, y, str(y), ha="center", va="bottom", fontsize=8)
    axs[0].set_title(f"training library: {int(lib.sum())} entries by stage_type (TURN_OFF: 0)", fontsize=9)
    # O1 GRASP query: candidate pool by condition and by source
    ti = 25
    conds = {}
    sup1 = ent["is_support"] & (ent["task_index"] == ti) & (ent["position"] == 0)
    sup10 = ent["is_support"] & (ent["task_index"] == ti) & (ent["position"] < 10)
    for name, allowed in (("L0", lib), ("L1", lib | sup1), ("L10", lib | sup10), ("support_only (1)", sup1)):
        c = allowed & (ent["stage_type"] == C.STAGE_ID["GRASP"])
        conds[name] = {"total": int(c.sum()), "target_task": int((c & (ent["task_index"] == ti)).sum()),
                       "same_suite_other_tasks": int((c & (ent["task_index"] != ti) & (ent["task_index"] >= 20) & (ent["task_index"] <= 29)).sum())}
    names = list(conds)
    tt = [conds[n]["target_task"] for n in names]
    oth = [conds[n]["total"] - conds[n]["target_task"] for n in names]
    axs[1].barh(names, oth, color="#BBB", label="other tasks (same stage_type)")
    axs[1].barh(names, tt, left=oth, color="#E45756", label="O1's own support entries")
    for y, n in enumerate(names):
        axs[1].text(conds[n]["total"], y, f" {conds[n]['target_task']} / {conds[n]['total']}", va="center", fontsize=8)
    axs[1].set_xscale("symlog", linthresh=50)
    axs[1].legend(fontsize=8, loc="lower right")
    axs[1].set_title("candidates of an O1 GRASP query (stage_type filter, not task_id)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG}/pool.png", dpi=110)
    plt.close(fig)
    NUM["library_by_stage_type"] = dict(zip(st_names, v))
    NUM["o1_grasp_pool"] = conds


def fig_probe():
    p = json.load(open(f"{PSR}/outputs/m2/probe_stats.json"))
    rules = ["K", "R", "K_nofilter", "R_nofilter", "K_task"]
    labels = ["K", "R", "K no filter", "R no filter", "K own task"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (k, t) in zip(axs, (("same_task_top1", "top-1 from the query's task"), ("dtw_top1_mean", "top-1 DTW of the next 25 EEF positions"),
                               ("gripper_agree_top1", "gripper events agree (top-1)"))):
        v = [p["rules"][r][k] for r in rules]
        a.bar(labels, v, color=["#4C78A8", "#BBB", "#72B7B2", "#DDD", "#F58518"])
        for x, y in enumerate(v):
            a.text(x, y, f"{y:.3f}", ha="center", va="bottom", fontsize=8)
        a.set_title(t, fontsize=9)
        a.tick_params(axis="x", labelsize=7)
    fig.suptitle(f"offline probe: {p['num_queries']} retrieval_probe + val frames against the training library (frozen encoder)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG}/probe.png", dpi=110)
    plt.close(fig)
    NUM["probe"] = {r: {k: p["rules"][r][k] for k in ("same_task_top1", "same_task_slot_top1", "dtw_top1_mean", "gripper_agree_top1",
                                                       "same_stage_mean", "near_duplicate_pairs_same_episode")} for r in rules}
    NUM["probe_oracle_dtw"] = p["oracle_own_task_same_stage_dtw_subsample"]


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for fn in (fig_flow, fig_splits, fig_query, fig_pool, fig_probe):
        fn()
        print(fn.__name__, "ok", flush=True)
    json.dump(NUM, open(f"{PSR}/outputs/report/figs_method.json", "w"), indent=1)
