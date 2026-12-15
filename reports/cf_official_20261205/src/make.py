"""Visual report of cf_official (the official ContextFlow weights on our held-out tasks).

  cd /high_perf_store3/users/fuhu/zero-wam/reports/cf_official_20261205
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Inputs: see data.py (read only). Writes numbers.json, figures/*.png, REPORT.md and REPORT_inline.md.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import HELD, M2A, RUNS, load  # noqa: E402
import figs  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
})
F = {"F1": "figures/fig1_reproduce.png", "F2": "figures/fig2_perturb.png", "F3": "figures/fig3_fate.png", "F4": "figures/fig4_parts.png",
     "F5": "figures/fig5_ext.png", "F6": "figures/fig6_probe.png", "F7": "figures/fig7_frames.png"}


def report_md(d: dict) -> str:
    n, e, pap = d["n"], d["e"], d["paper"]
    A = lambda m, p, part="held": n["agg"][f"{m}/{p}/{part}"]  # noqa: E731
    m2a = {lab: n["m2a"]["runs"][r]["total"] for r, lab in M2A.items()}
    m2b = {RUNS[m]: A(m, "none")["success"] for m in RUNS}
    s2 = [n["m2a"]["runs"][r]["tasks"]["S2"]["success"] for r in M2A] + [A(m, "none", "S2")["success"] for m in RUNS]
    pcf, pds = e["probe"]["cf_a2"], e["probe"]["cf_a2_demo_siglip"]
    rat = {m: {k: p[k]["act_mm"]["change"] / p[k]["state_mm"]["change"] for k in HELD} for m, p in (("cf", pcf), ("ds", pds))}
    s10 = {RUNS[m]: A(m, "shift10")["success"] for m in RUNS}
    sw = {RUNS[m]: A(m, "swap", "held_object")["success"] for m in RUNS}
    f10 = A("official", "shift10")["none_success_fate"]
    b10 = A("official", "shift10")["none_success"]
    fcf = A("cf_a2", "shift10")["none_success_fate"]
    bcf = A("cf_a2", "shift10")["none_success"]
    swo = A("official", "swap", "held_object")["first_close"]
    swc = A("cf_a2", "swap", "held_object")["first_close"]
    parts = {c: n["parts"][f"{c}/held"] for c in ("task", "images", "states", "actions", "states_actions", "all")}
    rt = {p: e["rt"][f"rt_{p}/{'held_object' if p == 'swap' else 'held'}"] for p in ("none", "shift5", "shift10", "swap")}
    oth = e["other"]
    pr = e["probe"]["official"]

    def rng(key):
        v = [pr[k][key]["change"] for k in HELD]
        return f"{min(v):.4f}–{max(v):.4f}"

    def ratio():
        r = [pr[k]["states"]["change"] / pr[k]["actions"]["change"] for k in HELD]
        return f"{min(r):.0f}–{max(r):.0f}"

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return f"""# 官方 ContextFlow 权重的测试：可视化（{now} UTC）

本文件由 `src/make.py` 生成，数字都从第 8 节列出的文件里读。这些文件是 cf_official 会话（qkjhj）的评测结果和它自己算的汇总。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：官方权重在 4 个留出任务上能复现论文的成功率。但它和我们复现的 CF* 一样，是照着示范轨迹走到示范里物体所在的位置：
- 目标挪 10 cm，成功减半左右；
- 和别的物体交换位置，全部失败；
- 把示范轨迹平移到物体的新位置，它就跟过去。

它读的是示范里末端走过的路线（状态序列），不读示范的画面。

## 1. 复现论文

![复现](figures/fig1_reproduce.png)

- 论文 {sum(pap.values())}/200（S1 {pap['S1']}、S2 {pap['S2']}、O1 {pap['O1']}、O2 {pap['O2']}，由百分比换算）。
- 官方客户端 3 个 run 是 {m2a['run 1']}、{m2a['run 2']}、{m2a['run 3']}/200。我们的客户端是 {m2b['run 1']}、{m2b['run 2']}、{m2b['run 3']}/200。两种客户端在 S1、O2 上逐次完全一致（`numbers.json` 的 `protocol`）。
- 对照：CF* {A('cf_a2', 'none')['success']}/200；开环照抄示范的动作，不用模型、不看画面，也有 {A('replay_open', 'none')['success']}/200。
- S2 在各 run 之间波动最大：两种客户端、3 个 run 是 {min(s2):d}–{max(s2):d}/50，论文 {pap['S2']}/50。

## 2. 挪动和交换目标物体

![挪动和交换](figures/fig2_perturb.png)

- 官方 3 个 run 挪 10 cm 后是 {s10['run 1']}、{s10['run 2']}、{s10['run 3']}/200，交换后是 {sw['run 1']}、{sw['run 2']}、{sw['run 3']}/100。
- CF* 是 {A('cf_a2', 'none')['success']} → {A('cf_a2', 'shift10')['success']}/200，交换 {A('cf_a2', 'swap', 'held_object')['success']}/100。
- 开环照抄示范挪 10 cm 是 {A('replay_open', 'shift10')['success']}/200。
- 用同一条示范微调 100 步的 B1 挪 10 cm 还有 {A('b1', 'shift10')['success']}/200，交换 {A('b1', 'swap', 'held_object')['success']}/100。
- 训练任务 TO1、TO2 上也一样：官方 run 1 挪 10 cm 是 {A('official', 'shift10', 'train')['success']}/100，交换 {A('official', 'swap', 'train')['success']}/100。

## 3. 去了哪里

![去向](figures/fig3_fate.png)

- **挪 10 cm**：官方 run 1 不动时成功的 {b10} 次里，仍然成功的有 {f10.get('success', 0)} 次。{f10.get('fail_old', 0)} 次（{100 * f10.get('fail_old', 0) / b10:.0f}%）变成第一次合夹爪离老位置更近而失败，{f10.get('fail_new', 0)} 次离新位置更近但失败。CF* 对应的是 {fcf.get('success', 0)}/{bcf}，{fcf.get('fail_old', 0)}（{100 * fcf.get('fail_old', 0) / bcf:.0f}%）去了老位置。
- **交换**：官方 run 1 第一次合夹爪离老位置更近的是 {swo['old']}/100，CF* 是 {swc['old']}/100。(c) 里的点几乎都贴在纵轴上：手停在老位置，离物体的新位置有 20–30 cm。
- 第 7 节的画面就是这样一次试验。

## 4. 把示范的一部分换成配对任务的

![示范成分替换](figures/fig4_parts.png)

| 换掉的部分 | 官方 run 1（成功 / 完成了配对任务） | CF* |
|---|---|---|
{chr(10).join(f"| {lab} | {parts[c]['official']} / {parts[c]['official_other']} | {parts[c]['cf']} / {parts[c]['cf_other']} |" for c, lab in (('task', '本任务示范（不换）'), ('images', '只换图像'), ('states', '只换状态'), ('actions', '只换动作'), ('states_actions', '状态和动作都换'), ('all', '全换')))}

- 官方模型只看示范的**状态**（末端走过的路线）：只换状态就从 {parts['task']['official']} 掉到 {parts['states']['official']}，只换动作还有 {parts['actions']['official']}，只换图像还有 {parts['images']['official']}。
- CF* 主要看示范的**动作**：只换动作是 {parts['actions']['cf']}，只换状态还有 {parts['states']['cf']}。
- 两个模型都几乎不看示范图像。

## 5. 平移示范、去掉指令、去掉示范

![扩展](figures/fig5_ext.png)

- **把示范平移到物体的新位置**（按物体的实际位移平移示范轨迹）：官方在不动 / 挪 5 cm / 挪 10 cm / 交换下是 {rt['none']['success']} / {rt['shift5']['success']} / {rt['shift10']['success']} / {rt['swap']['success']}；不平移是 {rt['none']['official_success']} / {rt['shift5']['official_success']} / {rt['shift10']['official_success']} / {rt['swap']['official_success']}。
  - 交换从 0 恢复到 {rt['swap']['success']}/100。CF* 平移后是 {rt['none']['cf_a2_rt_success']} / {rt['shift5']['cf_a2_rt_success']} / {rt['shift10']['cf_a2_rt_success']} / {rt['swap']['cf_a2_rt_success']}，几乎一样。
  - 恢复的主要是 O2；O1 仍然失败（`cf_official/outputs/report/REPORT_EXT.md` 问题 1）。
- **不给指令**还有 {oth['no_prompt/held']['success']}/200（给指令 {oth['no_prompt/held']['none']}），**去掉示范**是 {oth['no_demo/held']['success']}/200。
- **换成同一任务的第 2、3 条示范**是 {oth['demo_ep2/held']['success']}、{oth['demo_ep3/held']['success']}/200。
- 所以留出任务上，做哪个任务由示范决定，指令只起辅助作用。

## 6. 离线探针

![离线探针](figures/fig6_probe.png)

前 5 个预测动作的平均绝对变化，4 个任务的范围：
- **官方**：
  - 只换图像 {rng('images')}；
  - 只换状态 {rng('states')}；
  - 只换动作 {rng('actions')}；
  - 去掉示范 {rng('no_demo')}；
  - 去掉指令 {rng('no_prompt')}。
- 换状态引起的变化是换动作的 {ratio()} 倍，和第 4 节的闭环结果一致。
- CF* 不一样：换动作的变化是换状态的 S1 {rat['cf']['S1']:.1f}、S2 {rat['cf']['S2']:.1f}、O1 {rat['cf']['O1']:.1f}、O2 {rat['cf']['O2']:.1f} 倍，Spatial 上主要读动作，Object 上两者相当。CF*+DS 是 {min(rat['ds'].values()):.1f}–{max(rat['ds'].values()):.1f} 倍，更偏向动作。

## 7. 画面

![画面](figures/fig7_frames.png)

O2（拿番茄酱罐）第 0 次试验，官方 run 1：
- 不动时成功；
- 番茄酱罐和牛奶交换位置后，机械臂照旧去番茄酱罐原来的位置，抓起了换到那里的牛奶；
- 把示范平移到番茄酱罐的新位置后，它跟着去了新位置并成功。

## 8. 数字来源

| 内容 | 文件 |
|---|---|
| 复现、挪动和交换、去向、示范成分替换，以及 CF*、CF*+DS、B1、B0、开环照抄示范的汇总 | `{d['src']['numbers']}`（`m2a`、`agg`、`parts`、`protocol`） |
| 平移示范、去掉指令、去掉示范、换示范、离线探针 | `{d['src']['ext']}`（`rt`、`other`、`cf_side`、`probe`） |
| 第一次合夹爪的位置（散点） | `{d['src']['layout_official']}/<shift10,swap>/<suite>/task_XX.layout.json`；CF*：`{d['src']['layout_cf']}/...` |
| 画面 | {'、'.join(f'`{pathlib.Path(v).relative_to(pathlib.Path("/high_perf_store3/users/fuhu/zero-wam"))}`' for v in d['videos'].values())} |
| 论文的数 | `contextflow_pi05/outputs/report/REPORT.md` 第 4 节"论文：ContextFlow"一行（百分比 × 50） |
"""


def inline_md(md: str) -> str:
    refs = {}

    def ref(m):
        key = m.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = m.group(2)
        return f"![{m.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", ref, md)
    defs = [f"[{k}]: data:image/png;base64,{base64.b64encode((HERE / v).read_bytes()).decode()}" for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    d = load()
    FIG.mkdir(exist_ok=True)
    figs.fig_reproduce(d, HERE / F["F1"])
    figs.fig_perturb(d, HERE / F["F2"])
    figs.fig_fate(d, HERE / F["F3"])
    figs.fig_parts(d, HERE / F["F4"])
    figs.fig_ext(d, HERE / F["F5"])
    figs.fig_probe(d, HERE / F["F6"])
    figs.fig_frames(d, HERE / F["F7"])
    keep = {"paper": d["paper"], "scatter": d["scatter"], "videos": d["videos"], "src": d["src"]}
    (HERE / "numbers.json").write_text(json.dumps(keep, indent=1, ensure_ascii=False))
    md = report_md(d)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md,", len(F), "figures")


if __name__ == "__main__":
    main()
