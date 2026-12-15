"""CF* (cf_a2) vs CF*+DS (cf_a2_demo_siglip): architecture difference and results.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/cfa2_vs_ds_20261205
  source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh   # PYTHONPATH of the contextflow code (read only)
  mkdir -p tmp && JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp XDG_CACHE_HOME=tmp \
      python src/make.py && rm -rf tmp

Inputs: see collect.py. Writes numbers.json, figures/*.png, REPORT.md (figures linked) and REPORT_inline.md (embedded).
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
from collect import HELD, collect, params_of, totals  # noqa: E402
from fig_arch import GPUS, fig_architecture  # noqa: E402
from fig_results import fig_results  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
})


def M(x: int) -> str:
    return f"{x / 1e6:.1f}M"


def report_md(n: dict) -> str:
    c, cl, pr, tr = n["code"], n["closed_loop"], n["probes"], n["train"]
    own, lay, lt, fate = cl["own_renderer"], cl["layout"], cl["layout_train"], cl["fate"]
    sd, sp = cl["swap_demo"], cl["swap_demo_pairs"]
    a2, ds = "cf_a2", "cf_a2_demo_siglip"
    ta, fa = totals(n, a2)
    tb, fb = totals(n, ds)
    dsig = params_of(n, ds, "demo_siglip")[0]
    diff = "；".join(f"`{k}`：{v[0]} → {v[1]}" for k, v in c["model_diff"].items())
    tdiff = "训练配置除了名字以外完全相同" if not c["train_diff"] else "训练配置不同的字段：" + "、".join(c["train_diff"])
    dimg = [v["images"] for v in pr["ds"].values()]
    dsa = [v["state_actions"] for v in pr["ds"].values()]
    t = c["train"][a2]
    f10a, f10b = fate[a2]["shift10"], fate[ds]["shift10"]

    def pc(r):
        return f"{r['only_cf_a2']} / {r['only_ds']}，p = {r['p']:.2g}"

    def row(label, r, n_=200):
        return f"| {label} | {r['cf_a2']}/{n_} | {r['ds']}/{n_} | {pc(r)} |"

    def task_row(k):
        return f"| {k} | {lay['none'][k]['cf_a2']}（{own[k]['cf_a2']}） | {lay['none'][k]['ds']}（{own[k]['ds']}） | {pc(lay['none'][k])} |"

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return f"""# CF* 和 CF*+DS 的结构对比（{now} UTC）

本文件由 `src/make.py` 生成：结构和参数量直接从模型代码里读（`get_config` 加 CPU 上的抽象初始化），成功次数、探针和训练曲线从第 4 节列出的文件里读，配对检验按逐次结果重新算。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：CF*+DS 只在 CF* 上改了一处，就是示范帧用哪个图像编码器。CF* 里示范帧和当前图像共用一个 SigLIP，示范这一路截断梯度；CF*+DS 给示范帧单独配了一个 SigLIP（`demo_img`），从 pi05_base 的 SigLIP 复制而来，梯度从示范这一路回传。其他部分完全相同。这一改多出 {M(dsig)} 可训练参数，每步的 GPU 时间约是原来的 2.1 倍。结果是：不动时两者打平，挪 10 cm 以后 CF*+DS 更差，交换以后都是 0。它读示范图像只多了一点，反而更依赖示范里的动作。

## 1. 结构

![CF* 和 CF*+DS 的结构对比](figures/fig1_architecture.png)

| | CF* | CF*+DS |
|---|---|---|
| 示范帧经过的 SigLIP | 和当前图像共用一个（`PaliGemma/img`，{M(params_of(n, a2, 'siglip')[0])}） | 单独一个 `demo_img`（So400m/14，{M(dsig)}），初始化时从 pi05_base 的 SigLIP 复制 |
| 示范帧这一路的梯度 | `stop_gradient`：SigLIP 只从当前图像这一路学 | 回传到 `demo_img`：两个 SigLIP 各学各的，当前图像的 SigLIP 不再处理示范帧 |
| 可训练 / 冻结参数 | {M(ta)} / {M(fa)} | {M(tb)} / {M(fb)} |
| 训练 | {GPUS[a2]} 张 H20，中位 {tr[a2]['median_s_per_step']:.1f} s/步，{tr[a2]['wall_h']:.1f} 小时 | {GPUS[ds]} 张 H20，中位 {tr[ds]['median_s_per_step']:.1f} s/步，{tr[ds]['wall_h']:.1f} 小时 |
| 最后的训练 loss（第 {tr[a2]['steps'][-1]} 步） | {tr[a2]['loss'][-1]:.3f} | {tr[ds]['loss'][-1]:.3f} |

代码里逐字段比较两个配置：{tdiff}；模型配置只有 {len(c['model_diff'])} 个字段不同（{diff}）。

两版相同的部分：
- 底座 pi05_base；当前图像的 SigLIP 一起训练；
- 当前状态是动作专家里的一个连续 token（`state_proj`），提示词里只有指令；
- 上下文专家宽 {c['gemma']['gemma_2b_mlp4096']['width']}、{c['gemma']['gemma_2b_mlp4096']['depth']} 层、MLP {c['gemma']['gemma_2b_mlp4096']['mlp']}，层随机初始化；
- 三个 Perceiver 压缩器（{M(params_of(n, a2, 'compressors')[0])}），压成 128 个示范 token；
- 动作专家 gemma_300m 冻结，加 LoRA rank {c['gemma']['gemma_300m_lora']['lora_rank'].get('attn')}（{M(params_of(n, a2, 'ae_lora')[0])}）；
- 注意力、输出、{t['n_tasks']} 个训练任务、{t['steps']} 步、batch {t['batch']}、学习率、seed。

## 2. 结果

![CF* 和 CF*+DS 的结果](figures/fig2_results.png)

每格 50 次，初始状态 0–49，seed 7，每 5 步重新规划，给指令和 A8 示范。

**不动**（括号里是 Spatial 用原始渲染时的数，Object 两种协议相同）

| 任务 | CF* | CF*+DS | 只有 CF* 成功 / 只有 CF*+DS 成功（layout_test） |
|---|---|---|---|
{chr(10).join(task_row(k) for k in HELD)}
| 合计 | {lay['none']['all']['cf_a2']}/200（{own['all']['cf_a2']}） | {lay['none']['all']['ds']}/200（{own['all']['ds']}） | {pc(lay['none']['all'])}；原始渲染 {pc(own['all'])} |

**挪动和交换目标物体**（layout_test，全部颜色修正）

| 条件 | CF* | CF*+DS | 只有 CF* 成功 / 只有 CF*+DS 成功 |
|---|---|---|---|
{row('留出，挪 5 cm', lay['shift5']['all'])}
{row('留出，挪 10 cm', lay['shift10']['all'])}
{row('留出 O1+O2，交换', lay['swap']['all'], 100)}
{row('训练 TO1+TO2，不动', lt['none']['all'], 100)}
{row('训练 TO1+TO2，挪 10 cm', lt['shift10']['all'], 100)}
{row('训练 TO1+TO2，交换', lt['swap']['all'], 100)}
| 留出，挪 10 cm 后不动时成功的：保住 / 去老位置而失败 | {f10a.get('kept', 0)} / {f10a.get('old', 0)}（共 {f10a['base']}） | {f10b.get('kept', 0)} / {f10b.get('old', 0)}（共 {f10b['base']}） | |

**换掉示范的一部分**（demo_swap，4 个留出任务合计；括号里是完成了配对任务的次数）

| 条件 | CF* | CF*+DS | 只有 CF* 成功 / 只有 CF*+DS 成功 |
|---|---|---|---|
{chr(10).join(f"| {k} | {sd[a2][key]['success']}（{sd[a2][key]['other']}） | {sd[ds][key]['success']}（{sd[ds][key]['other']}） | {pc(sp[key])} |" for k, key in (('本任务示范', 'all_task'), ('只换图像', 'img_mm'), ('只换状态', 'state_mm'), ('只换动作', 'act_mm'), ('状态和动作都换', 'state_act_mm'), ('全换', 'all_mm')))}
| 去掉示范 | 没测 | {cl['ds_no_demo']['none']}/200 | |
| 换成配对任务的整条示范（以前的 c3） | 没测 | {cl['ds_no_demo']['mismatch']}/200 | |

**离线探针**（前 5 个预测动作的平均绝对变化，环境单位，噪声相同）

| 换掉的东西 | CF* | CF*+DS（O2 / S1 / O1） |
|---|---|---|
| 示范图像换成别的任务的 | {pr['cf_a2']['images'][0]:.4f}–{pr['cf_a2']['images'][1]:.4f} | {' / '.join(f"{pr['ds'][k]['images']:.4f}" for k in ('O2', 'S1', 'O1'))} |
| 示范状态和动作换成别的任务的 | S1 {pr['cf_a2']['state_actions_S1']:.3f} | {' / '.join(f"{pr['ds'][k]['state_actions']:.3f}" for k in ('O2', 'S1', 'O1'))} |
| 去掉示范 | 没测 | {' / '.join(f"{pr['ds'][k]['masked']:.3f}" for k in ('O2', 'S1', 'O1'))} |

## 3. 怎么读

- **加单独的示范编码器，本意是让模型从示范画面里认出目标物体，物体挪了也能找到。结果没有做到。**
- **示范图像只多读了一点。** 离线把示范图像换成别的任务的，CF*+DS 的预测变化是 {min(dimg):.4f}–{max(dimg):.4f}，CF* 是 {pr['cf_a2']['images'][0]:.4f}–{pr['cf_a2']['images'][1]:.4f}。但换掉示范的状态和动作是 {min(dsa):.3f}–{max(dsa):.3f}，大一个数量级以上。闭环里只换图像是 {sd[ds]['img_mm']['success']}/200，本任务示范是 {sd[ds]['all_task']['success']}/200。
- **它更依赖示范里的动作。**
  - 只换示范动作时，CF*+DS 在 O2 上做成了配对任务 {sd[ds]['act_mm']['other']} 次（CF* {sd[a2]['act_mm']['other']} 次）。
  - 目标挪 10 cm 后，不动时成功的试验 CF*+DS 只保住 {f10b.get('kept', 0)}/{f10b['base']}（{100 * f10b.get('kept', 0) / f10b['base']:.0f}%），{f10b.get('old', 0)}/{f10b['base']}（{100 * f10b.get('old', 0) / f10b['base']:.0f}%）变成照旧去老位置而失败。CF* 分别是 {100 * f10a.get('kept', 0) / f10a['base']:.0f}% 和 {100 * f10a.get('old', 0) / f10a['base']:.0f}%。
- **不动时合计一样，各任务方向相反**：S1 低，S2、O1 高。CF*+DS 的 S1 在原始渲染下是 {own['S1']['ds']}/50，换成颜色修正（只改了 Spatial 画面 0.3% 的像素）是 {lay['none']['S1']['ds']}/50。每个模型只训了一次，逐任务的差别不可靠。
- **代价**：多 {M(dsig)} 可训练参数，每步要对每个 batch 的 512 张示范帧做 SigLIP 的反向传播；每步的 GPU 时间约 2.1 倍（`contextflow_pi05/PROGRESS.md` 11-29 15:50 那条）。
- relayout 的判断是：训练时示范和当前场景来自同一任务、物体位置几乎一样，照着示范的状态和动作走就能把训练 loss 降下来，所以编码器再强，模型也没有理由去看示范画面。解耦配对针对的就是这一点。`rl_dec_ds`（CF*+DS 的结构加解耦配对）正在 xl5lq 上训练。

## 4. 数字来源

| 内容 | 文件 |
|---|---|
| 配置差别、参数量 | `contextflow_pi05/code/contextflow/config.py`（`cf_a2`、`cf_a2_demo_siglip`）、`model.py`（`embed_demo`、`merge_pretrained`）；`nnx.eval_shape` 抽象初始化后按模块数参数 |
| 不动，Spatial 原始渲染 | {'、'.join(f'`{p}/<task,none,mismatch>/`' for p in cl['src']['own_renderer'])} |
| 挪动和交换 | `{cl['src']['layout']}/<cf_a2,cf_a2_demo_siglip>/<none,shift5,shift10,swap>/<suite>/task_XX.json` 和 `.layout.json`（第一次合夹爪离老 / 新位置的距离） |
| 换掉示范的一部分 | `{cl['src']['demo_swap']}/<model>/<condition>/<suite>/task_XX.json`（`other_success` 是完成了配对任务） |
| 离线探针 | {'、'.join(f'`{p}`' for p in pr['src'])} |
| 训练 loss、速度、时长 | `{tr[a2]['log']}`、`{tr[ds]['log']}`；卡数见 `contextflow_pi05/PROGRESS.md` 11-29 15:50 那条 |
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
    n = collect()
    FIG.mkdir(exist_ok=True)
    fig_architecture(n, FIG / "fig1_architecture.png")
    fig_results(n, FIG / "fig2_results.png")
    (HERE / "numbers.json").write_text(json.dumps(n, indent=1, ensure_ascii=False, default=str))
    md = report_md(n)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md, 2 figures")


if __name__ == "__main__":
    main()
