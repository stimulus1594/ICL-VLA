# CF-A 和 CF-A2 的差别（2026-12-05 09:07 UTC）

本文件由 `src/make.py` 生成：结构和参数量直接从模型代码里读（`get_config` 加 CPU 上的抽象初始化），成功次数、探针和训练曲线从第 4 节列出的文件里读。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：CF-A2（配置 `cf_a2`，别的报告里叫 CF*）在 CF-A 上只改了三处：
- ① 当前机器人状态：从"离散成整数写进提示词"改成"连续值经 `state_proj` 变成动作专家的一个 token"；
- ② SigLIP：从冻结改成一起训练；
- ③ 上下文专家的 MLP：从 16384 缩到 4096。

底座、压缩器、动作专家（LoRA）、训练数据、步数和学习率都没变。留出任务从 36/200 升到 138/200。但是探针显示，CF-A2 并不读新加的状态 token，两版也都不看示范的图像。所以提升来自 ②、③，或者 ① 里"提示词不再带状态"这一半；三者没有分开做消融。

## 1. 结构

![CF-A 和 CF-A2 的结构对比](figures/fig1_architecture.png)

| | CF-A | CF-A2 |
|---|---|---|
| ① 当前机器人状态 | 分位数归一化后离散成 0–255 的整数，写进提示词（π0.5 格式：`Task: <指令>, State: s1 … s8;\nAction: `），由上下文专家读 | 连续值补零到 32 维，经 `state_proj`（33.8K，随机初始化）变成 1 个 token，放在动作专家的 50 个动作 token 前面（π0 的做法）；提示词只有指令 |
| ② SigLIP（414.8M） | 冻结 | 一起训练，但只通过当前图像这一路；示范帧过 SigLIP 后仍然加 stop_gradient |
| ③ 上下文专家（宽 2048，18 层，8 个 Q 头 / 1 个 KV 头） | MLP 16384，层 1981.9M | MLP 4096，层 622.9M |
| 可训练 / 冻结参数 | 2676.0M / 842.7M | 1731.9M / 427.9M |

代码里逐字段比较两个配置：训练配置除了名字以外完全相同；模型配置只有 3 个字段不同（`paligemma_variant`：'gemma_2b' → 'gemma_2b_mlp4096'；`freeze_siglip`：True → False；`continuous_state`：False → True）。

两版相同的部分：
- 底座 pi05_base。上下文专家的层随机初始化，词嵌入（526.6M）来自 pi05_base。
- 三个 Perceiver 压缩器（143.2M）：示范的 8 帧 × 2 个相机、128 步状态、128 步动作，压成 128 个示范 token。
- 动作专家 gemma_300m：底座 427.9M 冻结，LoRA rank 32 共 22.1M 训练；时间 t 用 adaRMS 调制。
- 注意力：示范块只看自己，当前块看示范块和自己，动作 token 看全部前缀。CF-A2 的状态 token 看前缀和自己，动作 token 也能看到它。
- 训练：36 个训练任务，20000 步，batch 32，cosine 学习率，不用 EMA，seed 42。

## 2. 结果

![CF-A 和 CF-A2 的结果](figures/fig2_results.png)

留出任务的协议：每个任务 50 次，初始状态 0–49，seed 7，每 5 步重新规划，给指令和 A8 示范。Spatial 用原始渲染，Object 用纹理颜色修正，两个模型相同。以前报告里 CF-A 的 34/200 是 Object 也用原始渲染时的数（O1、O2 的差别在噪声以内，`embodied_icl/outputs/cf_check/REPORT.md` 探针 3）。

| | CF-A | CF-A2 | 只有 CF-A 成功 / 只有 CF-A2 成功（配对精确 McNemar） |
|---|---|---|---|
| S1 | 0/50 | 35/50 | 0 / 35，p = 5.8e-11 |
| S2 | 0/50 | 30/50 | 0 / 30，p = 1.9e-09 |
| O1 | 11/50 | 25/50 | 6 / 20，p = 0.0094 |
| O2 | 25/50 | 48/50 | 1 / 24，p = 1.5e-06 |
| 合计 | 36/200 | 138/200 | 7 / 109，p = 1.2e-24 |
| 训练任务 | TS1 45，TS2 28，TO1 46，TO2 48（167/200），原始渲染 | TS1 没测，TS2 没测，TO1 50，TO2 50（100/100），颜色修正 | |
| 训练速度（4 张 H20） | 中位 2.7 s/步，15.7 小时 | 中位 1.7 s/步，10.1 小时 | 两次在不同的机器上 |
| 最后的训练 loss（第 19950 步） | 0.083 | 0.061 | |
| 状态探针：S1 / O2 / TO1 | 0.006 / 0.026 / 0.006 | 0.005 / 0.001 / 0.001 | B0：0.157 / 0.099 / 0.085 |
| 示范图像换成别的任务的（S1） | 0.0004 | 0.0003–0.0006 | |
| 示范状态和动作换成别的任务的（S1） | 0.143 | 0.114 | |

探针的数是前 5 个预测动作的平均绝对变化（环境单位，噪声相同）。"状态探针"把当前状态换成同一条示范 40 步以后的状态。

## 3. 怎么读

- **① 加的状态 token 没被用上。** CF-A2 几乎不读它：S1 上变 0.005，B0 是 0.157。CF-A2 的动作专家只训 LoRA。把整个动作专家放开训练的 `cf_a2_full` 能读状态（S1 0.114），但留出任务降到 91/200（S2 0/50）。
- **两版都不看示范的图像。** 把示范图像换成别的任务的，预测只变 0.0003–0.0006。闭环里 CF-A2 只换图像是 131/200，只换动作是 4/200（本任务示范 138/200）。CF-A 去掉示范、或者换成配对任务的示范，都是 0/200。两版用的都是示范里的状态和动作序列。
- **所以 36 → 138 的提升不来自"读当前状态"，也不来自"读示范图像"。** 剩下三个候选，都没单独测过：
  - ② 训练 SigLIP，当前图像看得更准；
  - ③ 上下文专家变小。层是随机初始化的，622.9M 可能比 1981.9M 在 20k 步里更容易训好；CF-A2 的训练 loss 也更低（0.061 对 0.083）；
  - ① 的另一半：提示词里不再有 8 个状态整数。
- **提升主要在 Spatial。** S1、S2 从 0、0 升到 35、30。CF-A 在 Spatial 的训练任务上也偏弱（TS2 28/50），说明它在 Spatial 上整体没学好，不只是留出任务。
- 每个模型只训了一次。

## 4. 数字来源

| 内容 | 文件 |
|---|---|
| 配置差别、参数量 | `contextflow_pi05/code/contextflow/config.py`（`cf_a`、`cf_a2`）、`model.py`；用 `nnx.eval_shape` 在 CPU 上抽象初始化后按模块数参数 |
| 留出任务 CF-A | `contextflow_pi05/outputs/eval/cf_a/c1/libero_spatial/task_03.json`, `contextflow_pi05/outputs/eval/cf_a/c1/libero_spatial/task_08.json`, `embodied_icl/outputs/cf_colorspace/cf_a_c1/libero_object/task_07.json`, `embodied_icl/outputs/cf_colorspace/cf_a_c1/libero_object/task_05.json` |
| 留出任务 CF-A2 | `contextflow_pi05/outputs/eval/cf_a2_19999/task/libero_spatial/task_03.json`, `contextflow_pi05/outputs/eval/cf_a2_19999/task/libero_spatial/task_08.json`, `contextflow_pi05/outputs/eval/cf_a2_19999/task/libero_object/task_07.json`, `contextflow_pi05/outputs/eval/cf_a2_19999/task/libero_object/task_05.json` |
| 训练任务 | `contextflow_pi05/outputs/eval/cf_a/c1/<suite>/task_XX.json`；CF-A2：`layout_test/outputs/eval/cf_a2/none/libero_object/task_0{4,9}.json` |
| 去掉 / 换掉示范 | contextflow_pi05/outputs/eval/cf_a/c{1,2,3}；demo_swap/outputs/eval/cf_a2/<condition> |
| 探针 | `embodied_icl/outputs/cf_check/state_probe.txt`、`demo_probe.txt`（B0、CF-A）；`contextflow_pi05/outputs/report/CFA2.md`（CF-A2、cf_a2_full） |
| 训练 loss、速度、时长 | `contextflow_pi05/logs/train_cf_a.log`、`contextflow_pi05/logs/train_cf_a2.log`；都用 4 张卡：`contextflow_pi05/PROGRESS.md` 11-26 14:30 那条（CF-A 用 GPU 0–3）和 11-29 15:50 那条（"1.8 s/step on 4 GPUs for cf_a2"） |
