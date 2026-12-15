"""Figures 2-7 of the critic visual report."""

from __future__ import annotations

import collections

import matplotlib.pyplot as plt
import numpy as np

from data import G1, HELD, NAME, frames, label_progress, ref_of

GC = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
C_SEEN, C_UNSEEN = "#1f4e79", "#e07a5f"


def _match(pred, gt, tol=10):
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    up, ug, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in up and j not in ug:
            up.add(i)
            ug.add(j)
            n += 1
    return n


def fig_scores(d, prof, path):
    fig = plt.figure(figsize=(20, 13.5))
    subs = fig.subfigures(2, 2, hspace=0.06, wspace=0.04)
    for x, sf in zip(prof, subs.flat):
        e = d["eps"][x["id"]]
        r = d["eps"][x["ref"]]
        M = len(r["sub_end"])
        gidx = list(r["sub_end"]) + [r["length"] - 1]
        thumbs = frames(r["suite"], r["task"], r["demo"], gidx)
        tp = _match(x["det"], e["sub_end"])
        sf.suptitle(f"{x['label']}\n{x['task_text']}\n测试示范 demo_{e['demo']}，目标帧来自参照示范 demo_{r['demo']}；"
                    f"标签边界 {len(e['sub_end'])} 个，判出 {len(x['det'])} 个，±10 步内对上 {tp} 个", fontsize=10, weight="bold")
        gs = sf.add_gridspec(2, M + 1, height_ratios=[1.25, 2.2], hspace=0.28)
        for k in range(M + 1):
            a = sf.add_subplot(gs[0, k])
            a.imshow(thumbs[k])
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_edgecolor(GC[k])
                s.set_linewidth(3)
            nm = r["sub_names"][k] if k < M else "参照示范的末帧"
            a.set_title(f"g{k + 1}：{nm}" if k < M else f"g{k + 1}：{nm}", fontsize=8.5, color=GC[k])
        ax = sf.add_subplot(gs[1, :])
        T = len(x["S"])
        for k in range(M + 1):
            ax.plot(np.arange(T), x["S"][:, k], color=GC[k], lw=1.6, label=f"f(o_t, g{k + 1})")
        for j, b in enumerate(e["sub_end"]):
            ax.axvline(b, color="black", ls="--", lw=1, label="标签：子任务结束" if j == 0 else None)
        for j, b in enumerate(x["det"]):
            ax.axvline(b, color="#d62728", lw=2, alpha=0.7, label="critic 判出的边界" if j == 0 else None)
        ax.set_xlabel("步（20 Hz）")
        ax.set_ylabel("分数 f")
        ax.legend(fontsize=8, loc="best", ncol=2)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def fig_progress(d, items, path):
    fig, axs = plt.subplots(3, 2, figsize=(17, 12.5))
    for (lab, e), ax in zip(items, axs.flat):
        cur = {m: d["curves"][m][str(e["id"])] for m in ("critic", "progress_reg", "time")}
        T = len(cur["critic"]["p"])
        t = np.arange(T)
        if e["source"] == "hdf5":
            ax.plot(t, label_progress(T, e["sub_end"]), color="black", ls="--", lw=1.6, label="标签算出的进度")
            for b in e["sub_end"]:
                ax.axvline(b, color="black", lw=0.8, ls=":")
        ax.plot(t, cur["time"]["p"], color="#999999", ls=":", lw=1.5, label="t/T")
        ax.plot(t, cur["progress_reg"]["p"], color="#2ca02c", lw=1.4, label="监督进度回归")
        ax.plot(t, cur["critic"]["p"], color="#1f4e79", lw=2.2, label="critic")
        for b in cur["critic"]["det"]:
            ax.axvline(b, color="#1f4e79", lw=1.2, alpha=0.6)
        fin = cur["critic"]["p"][-1]
        ax.set_title(f"{lab}（critic 最终进度 {fin:.2f}）", fontsize=10.5)
        ax.set_ylim(-0.03, 1.08)
        ax.set_xlabel("步（20 Hz）")
        ax.set_ylabel("进度")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def fig_metrics(d, path):
    m = d["metrics"]["methods"]
    order = ["critic", "critic@act", "critic_thr", "critic_no_act", "critic_no_sub", "critic_no_val", "critic_s2k", "critic_reg",
             "time", "progress_reg", "siglip_cos", "value_dgac"]
    keys = [("boundary_f1@10", "子目标边界 F1（±10 步）"), ("auc_final_progress", "成败 AUC（最终进度）"), ("fork_rank", "分叉排序")]
    fp = d["fork_prior"]
    fig, axs = plt.subplots(1, 3, figsize=(20, 9.6), sharey=True)
    y = np.arange(len(order))
    for ax, (k, title) in zip(axs, keys):
        for j, (part, col, lab) in enumerate((("seen", C_SEEN, "见过的任务"), ("unseen", C_UNSEEN, "没见过的任务（S1 S2 O1 O2）"))):
            v, lo, hi = [], [], []
            for meth in order:
                q = m[meth][part].get(k)
                if isinstance(q, dict):
                    v.append(q["value"])
                    ci = q.get("ci95") or [q["value"], q["value"]]
                    lo.append(q["value"] - ci[0])
                    hi.append(ci[1] - q["value"])
                else:
                    v.append(q if q is not None else np.nan)
                    lo.append(0)
                    hi.append(0)
            yy = y + (j - 0.5) * 0.38
            ax.barh(yy, v, 0.36, color=col, label=lab, xerr=[lo, hi], error_kw={"lw": 0.8, "capsize": 2})
            for a, b, h in zip(yy, v, hi):
                if not np.isnan(b):
                    ax.text(b + h + 0.012, a, f"{b:.3f}", va="center", fontsize=7.5)
        for part, ls in (("seen", "-"), ("unseen", "--")):
            g = G1[part].get(k)
            if g:
                col = C_SEEN if part == "seen" else C_UNSEEN
                ax.axvline(g, color=col, ls=ls, lw=1.2, label=f"G1 {'见过' if part == 'seen' else '没见过'} ≥ {g}")
        if k == "fork_rank":
            for part, col in (("test_seen", C_SEEN), ("test_unseen", C_UNSEEN)):
                pv = fp[part]["rung_prior_fork_rank"]["value"]
                ax.axvline(pv, color=col, ls=":", lw=1.8,
                           label=f"只按扰动类型打分：{'见过' if part == 'test_seen' else '没见过'} {pv:.3f}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=8.5, ncol=2)
        ax.axvline(0.5, color="#bbbbbb", lw=0.8)
        ax.set_xlim(0, 1.12)
        ax.set_title(title)
    axs[0].set_yticks(y, [NAME[o] for o in order], fontsize=9.5)
    axs[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def fig_unseen(d, path):
    m = d["metrics"]["methods"]
    meths = ["critic", "time", "progress_reg", "siglip_cos", "value_dgac"]
    fig = plt.figure(figsize=(20, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0])
    cols = [(k, "boundary_f1@10", "F1") for k in HELD] + [(k, "auc_final_progress", "AUC") for k in HELD]
    mat = np.array([[m[me]["unseen_per_task"][k][q] for k, q, _ in cols] for me in meths])
    ax.imshow(mat, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9.5)
    ax.axvline(3.5, color="white", lw=4)
    ax.set_xticks(range(len(cols)), [f"{k}\n{lab}" for k, _, lab in cols], fontsize=9)
    ax.set_yticks(range(len(meths)), [NAME[x] for x in meths], fontsize=9.5)
    nn = {k: (m["critic"]["unseen_per_task"][k]["n_success"], m["critic"]["unseen_per_task"][k]["n_failure"]) for k in HELD}
    ax.set_title("(a) 没见过的 4 个任务，分任务（AUC：成功 50 条，失败 " + "、".join(f"{k} {v[1]}" for k, v in nn.items()) + " 条）",
                 fontsize=10)
    runs = d["pu"]["runs"]
    for idx, (q, title) in enumerate((("boundary_f1@10", "(b) 边界 F1：val（见过的任务）对 4 个伪留出任务"),
                                      ("auc_final_progress", "(c) 成败 AUC：val 对 4 个伪留出任务"))):
        ax = fig.add_subplot(gs[idx + 1])
        for name, r in runs.items():
            v, p = r["val"].get(q), r["pu"].get(q)
            if v is None or p is None:
                continue
            base = name == "pu_baselines"
            ax.scatter(v, p, s=70 if base else 40, color="#777777" if base else "#1f4e79", marker="s" if base else "o", zorder=3)
            if base or name in ("pu_critic_pu_s2k", "pu_gate_abs", "pu_critic_pu_s5k_task"):
                lab = {"pu_baselines": "t/T", "pu_critic_pu_s2k": "只训 2k 步", "pu_gate_abs": "默认 30k 步",
                       "pu_critic_pu_s5k_task": "5k 步、同任务负样本"}[name]
                ax.annotate(lab, (v, p), textcoords="offset points", xytext=(5, 4), fontsize=8.5)
        ax.plot([0, 1], [0, 1], color="#bbbbbb", ls=":", lw=1)
        ax.set_xlim(0.4 if q == "boundary_f1@10" else 0.45, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("val（训练任务的 demo 40–44）")
        ax.set_ylabel("伪留出任务（训练时拿掉的 4 个训练任务）")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def fig_confound(d, path):
    m = d["metrics"]["methods"]
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.2), gridspec_kw={"width_ratios": [1.1, 1.2, 1]})
    ax = axs[0]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in d["image_check"]["gx_first_frames"]:
        for k in ("hdf5_hdf5", "raw", "rot180", "unified"):
            agg[r["suite"]][k].append(r["agent"][k])
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    labs = [("hdf5_hdf5", "HDF5 之间（参照）", "#5aa469"), ("raw", "gxllll 原样", "#d62728"), ("rot180", "转 180°", "#f2cc8f"),
            ("unified", "统一后", "#1f4e79")]
    x = np.arange(len(suites))
    for i, (k, lab, col) in enumerate(labs):
        v = [np.mean(agg[s][k]) for s in suites]
        ax.bar(x + (i - 1.5) * 0.2, v, 0.19, color=col, label=lab)
    ax.set_xticks(x, [s.replace("libero_", "") for s in suites])
    ax.set_ylabel("首帧平均像素差（0–255，俯视）")
    ax.set_ylim(0, 92)
    ax.set_title("(a) 图像统一：gxllll 首帧对 HDF5 最近的首帧")
    ax.legend(fontsize=8.5, ncol=2, loc="upper center")
    ax = axs[1]
    rows = [("critic", "auc_final_progress", "first_frame_progress_auc", "critic 进度"),
            ("critic", "auc_success_head", "first_frame_success_head_auc", "critic 成功概率头"),
            ("value_dgac", "auc_final_progress", "first_frame_progress_auc", "DGAC 进度读出"),
            ("value_dgac", "auc_success_head", "first_frame_success_head_auc", "DGAC 价值头"),
            ("progress_reg", "auc_final_progress", "first_frame_progress_auc", "监督进度回归")]
    y = np.arange(len(rows))
    for j, (part, col) in enumerate((("seen", C_SEEN), ("unseen", C_UNSEEN))):
        for i, (me, kf, k0, lab) in enumerate(rows):
            f0 = m[me][part][k0]
            fe = m[me][part][kf]["value"]
            yy = i + (j - 0.5) * 0.38
            ax.plot([f0, fe], [yy, yy], color=col, lw=1.5, alpha=0.6)
            ax.scatter([f0], [yy], color="white", edgecolor=col, s=55, zorder=3, label="第 0 帧" if (i == 0 and j == 0) else None)
            ax.scatter([fe], [yy], color=col, s=55, zorder=3, label=("最后一帧：见过" if j == 0 else "最后一帧：没见过") if i == 0 else None)
    ax.axvline(0.5, color="#888888", ls="--", lw=1)
    ax.text(0.51, -0.62, "0.5 = 分不开", ha="left", fontsize=8.5, color="#555555")
    ax.set_yticks(y, [r[3] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("AUC（HDF5 成功对 gxllll 失败）")
    ax.set_title("(b) 同一个分数在第 0 帧就能分开成败，说明它用了来源差别")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax = axs[2]
    rows = [("critic", "minhao_auc_final_progress", "critic 进度"), ("critic", "minhao_auc_success_head", "critic 成功概率头"),
            ("value_dgac", "minhao_auc_final_progress", "DGAC 进度读出"), ("value_dgac", "minhao_auc_success_head", "DGAC 价值头"),
            ("progress_reg", "minhao_auc_final_progress", "监督进度回归"), ("siglip_cos", "minhao_auc_final_progress", "SigLIP 余弦")]
    y = np.arange(len(rows))
    for j, (part, col) in enumerate((("seen", C_SEEN), ("unseen", C_UNSEEN))):
        v = [m[me][part][k]["value"] for me, k, _ in rows]
        ax.barh(y + (j - 0.5) * 0.38, v, 0.36, color=col, label="见过" if j == 0 else "没见过")
        for a, b in zip(y + (j - 0.5) * 0.38, v):
            ax.text(b + 0.01, a, f"{b:.3f}", va="center", fontsize=8)
    ax.set_yticks(y, [r[2] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel("AUC（Minhao 续写：成功对失败，同一个渲染器、同一个分叉点）")
    ax.set_title("(c) 没有来源差别时的成败预测")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def fig_train_fork(d, path):
    log = d["logs"]["critic"]
    st = [r["step"] for r in log]
    fig, axs = plt.subplots(1, 3, figsize=(20, 5.8))
    ax = axs[0]
    for k, lab, col in (("nce", "① InfoNCE", "#1f77b4"), ("sub", "② 子目标正样本", "#ff7f0e"), ("act", "③ 动作对比", "#2ca02c"),
                        ("val", "④ 成功概率头（MSE）", "#9467bd")):
        ax.plot(st, [r[f"val_{k}"] for r in log], color=col, lw=2, label=f"{lab}：val")
        ax.plot(st, [r[f"train_{k}"] for r in log], color=col, lw=1, ls="--", label=f"{lab}：train")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("损失")
    ax.set_title("(a) critic 的 4 项损失：train 一直降，val 的 ②③ 中途就回升")
    ax.legend(fontsize=7.5, ncol=2)
    ax = axs[1]
    for name, col in (("critic", "#1f4e79"), ("critic_no_val", "#9467bd")):
        lg = d["logs"][name]
        ax.plot([r["step"] for r in lg], [r["train_act_pair_acc"] for r in lg], color=col, ls="--", lw=1.2,
                label=f"{NAME[name]}：train")
        ax.plot([r["step"] for r in lg], [r["val_act_pair_acc"] for r in lg], color=col, lw=2, label=f"{NAME[name]}：val")
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("训练步数")
    ax.set_ylabel("动作对比的配对准确率")
    ax.set_title("(b) 动作对比项：训练分叉点上背下了答案")
    ax.legend(fontsize=8)
    ax = axs[2]
    fp = d["fork_prior"]
    rates = fp["train_success_rate_by_type"]
    zh = {"anchor": "原动作", "noise_sigma_0.05": "噪声 σ 0.05", "noise_sigma_0.15": "噪声 σ 0.15", "noise_sigma_0.35": "噪声 σ 0.35",
          "single_dim_freeze": "冻住一维", "cross_demo": "换成别的示范的动作"}
    ks = sorted(rates, key=lambda k: -rates[k])
    ax.barh(range(len(ks)), [rates[k] for k in ks], color="#8fb3d9")
    for i, k in enumerate(ks):
        ax.text(rates[k] + 0.01, i, f"{rates[k]:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(ks)), [zh.get(k, k) for k in ks])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("训练分叉点上这种续写成功的比例")
    m = d["metrics"]["methods"]
    ax.set_title(f"(c) 只按扰动类型打分：分叉排序 见过 {fp['test_seen']['rung_prior_fork_rank']['value']:.3f}、"
                 f"没见过 {fp['test_unseen']['rung_prior_fork_rank']['value']:.3f}\n"
                 f"critic 是 {m['critic']['seen']['fork_rank']['value']:.3f}、{m['critic']['unseen']['fork_rank']['value']:.3f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)
