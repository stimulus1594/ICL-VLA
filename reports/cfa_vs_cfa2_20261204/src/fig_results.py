"""Figure 2: results of CF-A and CF-A2 (closed loop, parameters, training loss, offline probes, demo conditions)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from collect import GROUPS, HELD, TRAIN, params_of, totals

C = {"cf_a": "#8c8c8c", "cf_a2": "#d1495b", "B0": "#4a78b5"}
NAME = {"cf_a": "CF-A", "cf_a2": "CF-A2"}
GZH = {"siglip": "SigLIP", "ctx_layers": "上下文专家的层", "ctx_embedder": "词嵌入", "compressors": "压缩器",
       "ae_base": "动作专家底座", "ae_lora": "LoRA", "proj": "投影层（含 state_proj）"}
GC = {"siglip": "#7fb3d5", "ctx_layers": "#f5b041", "ctx_embedder": "#f8d7a0", "compressors": "#82c785", "ae_base": "#b39ddb",
      "ae_lora": "#e57373", "proj": "#555555"}


def _held(ax, n):
    cl = n["closed_loop"]
    x = np.arange(len(HELD))
    for i, m in enumerate(("cf_a", "cf_a2")):
        ks = [cl["held"][m][k]["k"] for k in HELD]
        lo = [50 * cl["held"][m][k]["ci"][0] for k in HELD]
        hi = [50 * cl["held"][m][k]["ci"][1] for k in HELD]
        xs = x + (i - 0.5) * 0.38
        ax.bar(xs, ks, 0.36, color=C[m], label=f"{NAME[m]}（合计 {cl['held'][m]['total']}/200）")
        ax.errorbar(xs, ks, yerr=[np.array(ks) - lo, np.array(hi) - ks], fmt="none", ecolor="#222222", capsize=3, lw=1)
        for xx, k, top in zip(xs, ks, hi):
            ax.text(xx, top + 0.8, str(k), ha="center", va="bottom", fontsize=9)
    for j, k in enumerate(HELD):
        p = cl["pairs"][k]
        ax.text(j, 62, f"{p['only_cf_a']} / {p['only_cf_a2']}\np = {p['p']:.1g}", ha="center", va="bottom", fontsize=8.5,
                color="#444444")
    ax.set_xticks(x, list(HELD))
    ax.set_ylim(0, 72)
    ax.set_ylabel("成功次数（/50）")
    ax.set_xlabel("最上面一行：只有 CF-A 成功 / 只有 CF-A2 成功的初始状态数，配对精确 McNemar", fontsize=8.5)
    ax.set_title("(a) 留出任务，A8 示范（误差线：Wilson 95%）")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=8.5)


def _train(ax, n):
    cl = n["closed_loop"]
    x = np.arange(len(TRAIN))
    for i, m in enumerate(("cf_a", "cf_a2")):
        for j, k in enumerate(TRAIN):
            v = cl["train"][m][k]
            xx = j + (i - 0.5) * 0.38
            if v is None:
                ax.text(xx, 2, "没测", ha="center", va="bottom", fontsize=8.5, color=C[m], rotation=90)
                continue
            ax.bar(xx, v["k"], 0.36, color=C[m], label=NAME[m] if j == 2 else None)
            ax.text(xx, v["k"] + 1, str(v["k"]), ha="center", va="bottom", fontsize=9)
    ax.axhline(35, color="#999999", ls="--", lw=1)
    ax.text(1.5, 35.5, "70% 门槛", ha="center", va="bottom", fontsize=8, color="#777777")
    ax.set_xticks(x, list(TRAIN))
    ax.set_ylim(0, 64)
    ax.set_ylabel("成功次数（/50）")
    ax.set_title("(b) 训练任务（CF-A 原始渲染；CF-A2 颜色修正，TS1、TS2 没测）")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)


def _params(ax, n):
    for i, m in enumerate(("cf_a", "cf_a2")):
        left = 0.0
        for g in GROUPS:
            v, fr = params_of(n, m, g)
            if g == "proj":
                v += params_of(n, m, "state_proj")[0]
            ax.barh(i, v / 1e6, left=left, color=GC[g], hatch="///" if fr else None, edgecolor="#333333", lw=0.6,
                    label=GZH[g] if i == 0 else None)
            if v > 2e8:
                ax.text(left + v / 2e6, i, f"{v / 1e6:.0f}", ha="center", va="center", fontsize=8.5)
            left += v / 1e6
        tr, fr = totals(n, m)
        ax.text(left + 40, i, f"可训练 {tr / 1e6:.0f}M\n冻结 {fr / 1e6:.0f}M", va="center", fontsize=8.5)
    ax.set_yticks([0, 1], ["CF-A", "CF-A2"])
    ax.invert_yaxis()
    ax.set_xlim(0, 4300)
    ax.set_xlabel("参数量（M）；斜线 = 冻结")
    ax.set_title("(c) 参数量")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=4)


def _loss(ax, n):
    for m in ("cf_a", "cf_a2"):
        t = n["train"][m]
        s, l = np.array(t["steps"]), np.array(t["loss"])
        k = 5
        sm = np.convolve(l, np.ones(k) / k, mode="valid")
        ax.plot(s[k - 1:], sm, color=C[m], lw=1.6, label=f"{NAME[m]}：最后 {l[-1]:.3f}，{t['median_s_per_step']:.1f} s/步")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("训练 loss（5 个记录点滑动平均）")
    ax.set_title("(d) 训练 loss")
    ax.legend(fontsize=8.5)


def _probes(ax, n):
    pr = n["probes"]
    a2 = pr["cfa2_md"]["cf_a2"]
    cats = ["当前状态\n换掉（S1）", "当前状态\n换掉（O2）", "当前状态\n换掉（TO1）", "示范图像\n换成别的\n任务的（S1）",
            "示范状态和\n动作换成别的\n任务的（S1）"]
    vals = {
        "B0": [pr["state"]["B0"]["S1"], pr["state"]["B0"]["O2"], pr["state"]["B0"]["TO1"], None, None],
        "cf_a": [pr["state"]["CF-A"]["S1"], pr["state"]["CF-A"]["O2"], pr["state"]["CF-A"]["TO1"],
                 pr["demo"]["CF-A"]["S1"]["images"], pr["demo"]["CF-A"]["S1"]["state_actions"]],
        "cf_a2": [a2["state"]["S1"], a2["state"]["O2"], a2["state"]["TO1"], a2["images"][1], a2["state_actions_S1"]],
    }
    x = np.arange(len(cats))
    for i, m in enumerate(("B0", "cf_a", "cf_a2")):
        for j, v in enumerate(vals[m]):
            if v is None:
                continue
            xx = j + (i - 1) * 0.27
            ax.bar(xx, v, 0.25, color=C[m], label=(NAME.get(m, "B0（不给示范）") if j == 0 or (m != "B0" and j == 3) else None))
            lab = f"{v:.4f}" if v < 0.001 else f"{v:.3f}"
            if m == "cf_a2" and j == 3 and a2["images"][0] != a2["images"][1]:
                lab = f"{a2['images'][0]:.4f}–\n{a2['images'][1]:.4f}"
            ax.text(xx, v * 1.15, lab, ha="center", va="bottom", fontsize=7.5, rotation=90)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    ax.legend(keep.values(), keep.keys(), fontsize=8.5, loc="upper left")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xticks(x, cats, fontsize=8)
    ax.set_ylabel("前 5 个动作的平均变化（环境单位）")
    ax.set_title("(e) 离线探针：换掉一样输入，预测变多少")


def _demo(ax, n):
    d = n["demo"]
    rows = [("CF-A：本任务示范", d["cf_a"]["c1"], "cf_a"), ("CF-A：去掉示范", d["cf_a"]["c2"], "cf_a"),
            ("CF-A：换成配对任务的示范", d["cf_a"]["c3"], "cf_a"), ("CF-A2：本任务示范", d["cf_a2"]["all_task"], "cf_a2"),
            ("CF-A2：只换图像", d["cf_a2"]["img_mm"], "cf_a2"), ("CF-A2：只换状态", d["cf_a2"]["state_mm"], "cf_a2"),
            ("CF-A2：只换动作", d["cf_a2"]["act_mm"], "cf_a2"), ("CF-A2：状态和动作都换", d["cf_a2"]["state_act_mm"], "cf_a2"),
            ("CF-A2：全换", d["cf_a2"]["all_mm"], "cf_a2")]
    for i, (lab, v, m) in enumerate(rows):
        ax.barh(i, v, color=C[m])
        ax.text(v + 2, i, str(v), va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 215)
    ax.set_xlabel("4 个留出任务合计成功次数（/200）")
    ax.set_title("(f) 闭环：把示范的一部分换成配对任务的")
    ax.text(0.99, 0.02, "CF-A 这三格都用原始渲染（O1、O2 未做颜色修正）\nCF-A2 这几格 Object 用颜色修正（demo_swap）",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#444444")


def fig_results(n: dict, path) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(19, 10.5))
    _held(axs[0, 0], n)
    _train(axs[0, 1], n)
    _params(axs[0, 2], n)
    _loss(axs[1, 0], n)
    _probes(axs[1, 1], n)
    _demo(axs[1, 2], n)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
