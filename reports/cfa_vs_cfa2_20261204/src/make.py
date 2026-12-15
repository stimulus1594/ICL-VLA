"""CF-A vs CF-A2 (cf_a2, CF*): what differs in the model and what it changed.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/cfa_vs_cfa2_20261204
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
from collect import HELD, TRAIN, collect, params_of, totals  # noqa: E402
from fig_arch import fig_architecture  # noqa: E402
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
    c, cl, pr, tr, d = n["code"], n["closed_loop"], n["probes"], n["train"], n["demo"]
    ha, hb = cl["held"]["cf_a"], cl["held"]["cf_a2"]
    pa = cl["pairs"]["all"]
    a2p, fullp = pr["cfa2_md"]["cf_a2"], pr["cfa2_md"]["cf_a2_full"]
    sa, b0 = pr["state"]["CF-A"], pr["state"]["B0"]
    da = pr["demo"]["CF-A"]["S1"]
    g2, g4 = c["gemma"]["gemma_2b"], c["gemma"]["gemma_2b_mlp4096"]
    la, lb = params_of(n, "cf_a", "ctx_layers")[0], params_of(n, "cf_a2", "ctx_layers")[0]
    ta, fa = totals(n, "cf_a")
    tb, fb = totals(n, "cf_a2")
    t = c["train"]["cf_a"]
    full_tot = sum(pr["cfa2_full_held"].values())
    diff = "；".join(f"`{k}`：{v[0]} → {v[1]}" for k, v in c["model_diff"].items())
    tdiff = ("训练配置除了名字以外完全相同" if not c["train_diff"]
             else "训练配置不同的字段：" + "；".join(f"`{k}`" for k in c["train_diff"]))

    def task_row(k):
        p = cl["pairs"][k]
        return f"| {k} | {ha[k]['k']}/50 | {hb[k]['k']}/50 | {p['only_cf_a']} / {p['only_cf_a2']}，p = {p['p']:.2g} |"

    def tr_cell(m):
        v = cl["train"][m]
        return "，".join(f"{k} {v[k]['k']}" if v[k] else f"{k} 没测" for k in TRAIN) + (
            f"（{sum(x['k'] for x in v.values() if x)}/{50 * sum(1 for x in v.values() if x)}）")

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return f"""# CF-A 和 CF-A2 的差别（{now} UTC）

本文件由 `src/make.py` 生成：结构和参数量直接从模型代码里读（`get_config` 加 CPU 上的抽象初始化），成功次数、探针和训练曲线从第 4 节列出的文件里读。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：CF-A2（配置 `cf_a2`，别的报告里叫 CF*）在 CF-A 上只改了三处：
- ① 当前机器人状态：从"离散成整数写进提示词"改成"连续值经 `state_proj` 变成动作专家的一个 token"；
- ② SigLIP：从冻结改成一起训练；
- ③ 上下文专家的 MLP：从 {g2['mlp']} 缩到 {g4['mlp']}。

底座、压缩器、动作专家（LoRA）、训练数据、步数和学习率都没变。留出任务从 {ha['total']}/200 升到 {hb['total']}/200。但是探针显示，CF-A2 并不读新加的状态 token，两版也都不看示范的图像。所以提升来自 ②、③，或者 ① 里"提示词不再带状态"这一半；三者没有分开做消融。

## 1. 结构

![CF-A 和 CF-A2 的结构对比](figures/fig1_architecture.png)

| | CF-A | CF-A2 |
|---|---|---|
| ① 当前机器人状态 | 分位数归一化后离散成 0–255 的整数，写进提示词（π0.5 格式：`Task: <指令>, State: s1 … s8;\\nAction: `），由上下文专家读 | 连续值补零到 32 维，经 `state_proj`（{params_of(n, 'cf_a2', 'state_proj')[0] / 1e3:.1f}K，随机初始化）变成 1 个 token，放在动作专家的 50 个动作 token 前面（π0 的做法）；提示词只有指令 |
| ② SigLIP（{M(params_of(n, 'cf_a', 'siglip')[0])}） | 冻结 | 一起训练，但只通过当前图像这一路；示范帧过 SigLIP 后仍然加 stop_gradient |
| ③ 上下文专家（宽 {g2['width']}，{g2['depth']} 层，{g2['heads']} 个 Q 头 / {g2['kv_heads']} 个 KV 头） | MLP {g2['mlp']}，层 {M(la)} | MLP {g4['mlp']}，层 {M(lb)} |
| 可训练 / 冻结参数 | {M(ta)} / {M(fa)} | {M(tb)} / {M(fb)} |

代码里逐字段比较两个配置：{tdiff}；模型配置只有 {len(c['model_diff'])} 个字段不同（{diff}）。

两版相同的部分：
- 底座 pi05_base。上下文专家的层随机初始化，词嵌入（{M(params_of(n, 'cf_a', 'ctx_embedder')[0])}）来自 pi05_base。
- 三个 Perceiver 压缩器（{M(params_of(n, 'cf_a', 'compressors')[0])}）：示范的 8 帧 × 2 个相机、128 步状态、128 步动作，压成 128 个示范 token。
- 动作专家 gemma_300m：底座 {M(params_of(n, 'cf_a', 'ae_base')[0])} 冻结，LoRA rank {c['gemma']['gemma_300m_lora']['lora_rank'].get('attn')} 共 {M(params_of(n, 'cf_a', 'ae_lora')[0])} 训练；时间 t 用 adaRMS 调制。
- 注意力：示范块只看自己，当前块看示范块和自己，动作 token 看全部前缀。CF-A2 的状态 token 看前缀和自己，动作 token 也能看到它。
- 训练：{t['n_tasks']} 个训练任务，{t['steps']} 步，batch {t['batch']}，cosine 学习率，{'不用 EMA' if t['ema'] is None else f"EMA {t['ema']}"}，seed {t['seed']}。

## 2. 结果

![CF-A 和 CF-A2 的结果](figures/fig2_results.png)

留出任务的协议：每个任务 50 次，初始状态 0–49，seed 7，每 5 步重新规划，给指令和 A8 示范。Spatial 用原始渲染，Object 用纹理颜色修正，两个模型相同。以前报告里 CF-A 的 {d['cf_a']['c1']}/200 是 Object 也用原始渲染时的数（O1、O2 的差别在噪声以内，`embodied_icl/outputs/cf_check/REPORT.md` 探针 3）。

| | CF-A | CF-A2 | 只有 CF-A 成功 / 只有 CF-A2 成功（配对精确 McNemar） |
|---|---|---|---|
{chr(10).join(task_row(k) for k in HELD)}
| 合计 | {ha['total']}/200 | {hb['total']}/200 | {pa['only_cf_a']} / {pa['only_cf_a2']}，p = {pa['p']:.2g} |
| 训练任务 | {tr_cell('cf_a')}，原始渲染 | {tr_cell('cf_a2')}，颜色修正 | |
| 训练速度（4 张 H20） | 中位 {tr['cf_a']['median_s_per_step']:.1f} s/步，{tr['cf_a']['wall_h']:.1f} 小时 | 中位 {tr['cf_a2']['median_s_per_step']:.1f} s/步，{tr['cf_a2']['wall_h']:.1f} 小时 | 两次在不同的机器上 |
| 最后的训练 loss（第 {tr['cf_a']['steps'][-1]} 步） | {tr['cf_a']['loss'][-1]:.3f} | {tr['cf_a2']['loss'][-1]:.3f} | |
| 状态探针：S1 / O2 / TO1 | {sa['S1']:.3f} / {sa['O2']:.3f} / {sa['TO1']:.3f} | {a2p['state']['S1']:.3f} / {a2p['state']['O2']:.3f} / {a2p['state']['TO1']:.3f} | B0：{b0['S1']:.3f} / {b0['O2']:.3f} / {b0['TO1']:.3f} |
| 示范图像换成别的任务的（S1） | {da['images']:.4f} | {a2p['images'][0]:.4f}–{a2p['images'][1]:.4f} | |
| 示范状态和动作换成别的任务的（S1） | {da['state_actions']:.3f} | {a2p['state_actions_S1']:.3f} | |

探针的数是前 5 个预测动作的平均绝对变化（环境单位，噪声相同）。"状态探针"把当前状态换成同一条示范 40 步以后的状态。

## 3. 怎么读

- **① 加的状态 token 没被用上。** CF-A2 几乎不读它：S1 上变 {a2p['state']['S1']:.3f}，B0 是 {b0['S1']:.3f}。CF-A2 的动作专家只训 LoRA。把整个动作专家放开训练的 `cf_a2_full` 能读状态（S1 {fullp['state']['S1']:.3f}），但留出任务降到 {full_tot}/200（S2 {pr['cfa2_full_held']['S2']}/50）。
- **两版都不看示范的图像。** 把示范图像换成别的任务的，预测只变 0.0003–0.0006。闭环里 CF-A2 只换图像是 {d['cf_a2']['img_mm']}/200，只换动作是 {d['cf_a2']['act_mm']}/200（本任务示范 {d['cf_a2']['all_task']}/200）。CF-A 去掉示范、或者换成配对任务的示范，都是 {d['cf_a']['c2']}/200。两版用的都是示范里的状态和动作序列。
- **所以 {ha['total']} → {hb['total']} 的提升不来自"读当前状态"，也不来自"读示范图像"。** 剩下三个候选，都没单独测过：
  - ② 训练 SigLIP，当前图像看得更准；
  - ③ 上下文专家变小。层是随机初始化的，{M(lb)} 可能比 {M(la)} 在 {t['steps'] // 1000}k 步里更容易训好；CF-A2 的训练 loss 也更低（{tr['cf_a2']['loss'][-1]:.3f} 对 {tr['cf_a']['loss'][-1]:.3f}）；
  - ① 的另一半：提示词里不再有 8 个状态整数。
- **提升主要在 Spatial。** S1、S2 从 {ha['S1']['k']}、{ha['S2']['k']} 升到 {hb['S1']['k']}、{hb['S2']['k']}。CF-A 在 Spatial 的训练任务上也偏弱（TS2 {cl['train']['cf_a']['TS2']['k']}/50），说明它在 Spatial 上整体没学好，不只是留出任务。
- 每个模型只训了一次。

## 4. 数字来源

| 内容 | 文件 |
|---|---|
| 配置差别、参数量 | `contextflow_pi05/code/contextflow/config.py`（`cf_a`、`cf_a2`）、`model.py`；用 `nnx.eval_shape` 在 CPU 上抽象初始化后按模块数参数 |
| 留出任务 CF-A | {', '.join(f"`{n['closed_loop']['files'][f'cf_a/{k}']}`" for k in HELD)} |
| 留出任务 CF-A2 | {', '.join(f"`{n['closed_loop']['files'][f'cf_a2/{k}']}`" for k in HELD)} |
| 训练任务 | `contextflow_pi05/outputs/eval/cf_a/c1/<suite>/task_XX.json`；CF-A2：`layout_test/outputs/eval/cf_a2/none/libero_object/task_0{{4,9}}.json` |
| 去掉 / 换掉示范 | {d['src']['cf_a']}；{d['src']['cf_a2']} |
| 探针 | `embodied_icl/outputs/cf_check/state_probe.txt`、`demo_probe.txt`（B0、CF-A）；`contextflow_pi05/outputs/report/CFA2.md`（CF-A2、cf_a2_full） |
| 训练 loss、速度、时长 | `{tr['cf_a']['log']}`、`{tr['cf_a2']['log']}`；都用 4 张卡：`contextflow_pi05/PROGRESS.md` 11-26 14:30 那条（CF-A 用 GPU 0–3）和 11-29 15:50 那条（"1.8 s/step on 4 GPUs for cf_a2"） |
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
