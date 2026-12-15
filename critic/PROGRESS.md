# PROGRESS：示范子目标对比 critic 第一版

执行记录，按里程碑写。时间是 UTC，主机名 `t-20261129233914-d5f44-worker-0`（下文简称 d5f44）。

## M0 环境（2026-12-02 09:27 UTC，d5f44）

- **主机**：`hostname` = `t-20261129233914-d5f44-worker-0`。
- **GPU**：8 张 H20，每张显存占用 3 MiB、利用率 0%，`nvidia-smi --query-compute-apps` 没有进程。
- **环境脚本**：`critic/env.sh` 照 `contextflow_pi05/env.sh` 抄。改动：
  - PYTHONPATH 第一项换成 `critic/code_cf`，末尾加 `critic/lib`；
  - 设 `PYTHONDONTWRITEBYTECODE=1`；
  - `HF_HOME`、`OPENPI_DATA_HOME`、`TMPDIR`、`XDG_CACHE_HOME`、matplotlib/torch/triton/jax 缓存都指到 `critic/.cache/`，原来指向 `icl/.cache` 的 `OPENPI_DATA_HOME` 也改了，避免往只读目录写；
  - 另加数据路径变量 `CR_HDF5`、`CR_SUBTASKS`、`CR_GX`、`CR_MH`、`CR_PI05`。
  - Python 3.11.16，jax 0.5.3，flax 0.10.2，torch 2.7.1+cu126。
- **代码**：`git clone contextflow_pi05/code critic/code_cf`，`checkout --detach demo_swap_m1`，HEAD = `808064f`。clone 时源仓库 `.git` 目录的修改时间变成了 09:27（本地 clone 的临时文件），里面没有文件被改动或留下（`find -newermt` 只列出目录本身）。
- **仓库**：`critic/` 已 `git init`，只跟踪 `lib/`、`scripts/`、`tests/`、`env.sh`、`.gitignore`。
- **数据读取**：`scripts/m0_check.py`，结果在 `outputs/eval/m0_check.json`，日志 `logs/m0_check.log`，5 项检查全部通过：

  | 来源 | 条数 | 帧数 | 说明 |
  | --- | --- | --- | --- |
  | LIBERO HDF5 | 130 个文件 × 50 = 6,500 条 | 1,007,618 | 每条 `num_samples` 和子任务标签的 `T` 全部一致 |
  | 子任务标签 | 6,500 条 | | 130 个 json，每条 1–4 个子任务 |
  | gxllll | 4 × 300 = 1,200 条 | 396,000 | 长度全部是超时步数：Spatial 220、Object 280、Goal 300、LIBERO-10 520 |
  | Minhao | 500 条示范，9,000 条续写，1,500 段历史 | | 全部 `ok`；`success_any` 为真的续写 3,938 条 |

- **gxllll 任务对应**：`episodes.jsonl` 的任务字符串和 HDF5 `problem_info.language_instruction` 一一对应（40 个全部唯一匹配）。gxllll 的 `task_index` 顺序和 LIBERO 基准顺序不同（Goal、LIBERO-10 不一样），所以一律按任务字符串对应，不用 `task_index`。
- **留出任务**：按 LIBERO 的 `libero_suite_task_map` 查到 S1 = `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate`，S2 = `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate`，O1 = `pick_up_the_milk_and_place_it_in_the_basket`，O2 = `pick_up_the_tomato_sauce_and_place_it_in_the_basket`。gxllll 里的失败回合数：S1 27、S2 32、O1 74、O2 19，都不少于 10 条，AUC 能算。
- **Minhao 的 anchor 续写也会失败**：anchor（示范原动作）只有 967/1,500 成功，因为重放不确定。所以分叉排序按 `success_any` 配对，不假设 anchor 一定是好的。

## M1 特征（2026-12-02 09:30–11:55 UTC，d5f44）

### 图像统一

**统一格式**：128×128，HDF5 的方向（robosuite 原始渲染，上下颠倒的 OpenGL 方向），HDF5 的颜色。SigLIP 编码时再统一转 180° 成正向（和 openpi 给 π0.5 的方向一样），缩放到 224。三种来源的处理：

| 来源 | 问题 | 处理 |
| --- | --- | --- |
| HDF5 | 基准 | 不变 |
| gxllll | 256×256；转了 180°；LIBERO-Object 场景整体偏暗（地板 RGB 约 111/101/93，HDF5 是 145/139/133） | 转回 180°，再用像素翻译网络 256→128；最后在 SigLIP 特征上做一次线性校正 |
| Minhao | 128×128、方向和 HDF5 一样，但机械臂渲染成绿/蓝/黄色，夹爪是深蓝色（另一个渲染器） | 像素翻译网络 128→128；最后在 SigLIP 特征上做一次线性校正 |

**找原因**：
- Object 偏暗：MuJoCo 3.8.1 会读 PNG 纹理的 sRGB 标记（`embodied_icl/eicl/cf_colorspace_eval.py` 里记过）。本机默认渲染 Object 场景，平均色 112/102/94，和 gxllll 一致；所有纹理加 `colorspace="linear"` 后是 144/138/132，和 HDF5 一致。其余三个套件没有这个问题。
- Minhao 的颜色：用 HDF5 的 XML 在本机渲染 Minhao 续写记录下来的 `final_state`，几何完全重合，只有机械臂和夹爪的颜色不同。

**配对数据**（`scripts/m1_render_pairs.py`）：只把记录下来的仿真状态放进环境渲染，不重放动作。
- gxllll：40 个任务，每个训练任务取 demo 0、5、…、40 训练，demo 45、47 验证；留出任务只取 demo 0、5 验证。每 8 步一个状态，x = 默认纹理 256×256，y = linear 纹理 128×128，共 8,945 对。
- Minhao：x = 每条续写的最后一帧，y = 它的 `final_state` 的 linear 渲染，共 9,000 对；demo 45–49 和 S1、S2 只用来验证。
- 核对渲染：linear 渲染和 HDF5 同一状态的记录帧平均像素差 0.2–3.0（0–255）。HDF5 的 `obs[t]` 是第 t 个动作之后的观测，对应 `states[t+1]`（本机渲染 `states[40]` 和 `obs[39]` 只差 1.0，和 `obs[40]` 差 9.3）。
- 两个坑：(1) MuJoCo 在一个进程里按文件名缓存纹理，先编译的纹理模式会被后面沿用。所以默认和 linear 两种模式分进程渲染，`StateRenderer` 会检查一个进程只用一种模式。(2) 本机 GPU 2 的 EGL 渲染出全黑图（每秒 6.6 帧），GPU 6 上的渲染进程会无报错退出或卡住。渲染只用 GPU 0、1、3、4、5、7；坏掉的配对文件按"有一帧标准差 < 5"检出并重渲。GPU 2、6 跑 CUDA 计算正常。

**翻译网络**（`lib/crit/translate.py`，`scripts/m1_train_translator.py`）：小 U-Net，输出 = 输入（gxllll 是 2×2 平均下采样）+ 残差，L1 损失，8,000 步。验证对上的平均像素差：

| 网络 | 翻译前 | 翻译后 | 其中 Object（只 gxllll） |
| --- | --- | --- | --- |
| gxllll 俯视 | 9.40 | 1.32 | 36.24 → 1.48 |
| gxllll 腕部 | 9.53 | 1.41 | 37.24 → 2.23 |
| Minhao 俯视 | 21.21 | 1.35 | |
| Minhao 腕部 | 13.51 | 1.42 | |

**特征空间的线性校正**（`scripts/m1_feature_align.py`）：像素差很小，但 SigLIP 对翻译输出的轻微平滑敏感，所以再拟合一个岭回归 y ≈ W·u + b（1152→1152）。只用训练任务的配对拟合，岭系数在训练任务的一半验证对上选，另一半和留出任务的配对只用来报告。和同一状态 linear 渲染的 SigLIP 余弦：

| | 只翻译 | 翻译 + 线性校正 | 留出任务：只翻译 → 加校正 |
| --- | --- | --- | --- |
| gxllll 俯视 | 0.9946 | 0.9980 | 0.9950 → 0.9975 |
| gxllll 腕部 | 0.9874 | 0.9945 | 0.9872 → 0.9929 |
| Minhao 俯视 | 0.9947 | 0.9982 | 0.9950 → 0.9982 |
| Minhao 腕部 | 0.9939 | 0.9967 | 0.9945 → 0.9966 |

作为参照，linear 渲染和 HDF5 记录帧（同一状态）的余弦是 0.9961（俯视）和 0.9967（腕部）。校正只在合并特征库时用（`outputs/features/bank/`），每条 episode 的 npz 里存的是校正前的特征。

**GOAL 要求的核对**（`scripts/m1_image_check.py` → `outputs/eval/image_check.json`，示例图 `outputs/report/figures/image_unification.png`）：

1. gxllll 和 HDF5，同一任务的首帧逐个比：每个任务取 5 条 gxllll，和 HDF5 demo 0–19 首帧里最近的那个比平均像素差。参照是 HDF5 首帧之间互相比（初始布局本来就不一样）。

   | 套件 | 相机 | HDF5 之间 | 原样 | 转 180° | 统一后 |
   | --- | --- | --- | --- | --- | --- |
   | Spatial | 俯视 | 4.38 | 70.02 | 5.10 | 5.00 |
   | Object | 俯视 | 3.25 | 54.30 | 40.42 | 5.24 |
   | Goal | 俯视 | 4.74 | 73.07 | 5.22 | 5.13 |
   | LIBERO-10 | 俯视 | 5.36 | 66.00 | 6.18 | 5.85 |
   | Spatial | 腕部 | 10.02 | 74.11 | 10.28 | 10.14 |
   | Object | 腕部 | 13.30 | 73.11 | 45.84 | 12.81 |
   | Goal | 腕部 | 12.65 | 73.47 | 12.59 | 12.46 |
   | LIBERO-10 | 腕部 | 9.84 | 40.69 | 10.03 | 9.94 |

   转 180° 是对的方向（原样差 40–74）；Object 的颜色差统一后消失，和其他套件一样，只比 HDF5 之间的差多不到 2。
2. Minhao 和 HDF5，同一条示范同一步：`history_<t>[j]` 对 HDF5 的 `obs[j]`（两者都是第 j 个动作之后的观测），j ∈ {0, 1, 2, 5, 10}，10 个任务 × demo 0、20、45。俯视平均像素差 12.09 → 2.52，腕部 14.26 → 6.24；第 0 步俯视 11.91 → 2.48。剩下的差来自重放本身的偏差。

### 特征缓存

- `lib/crit/siglip.py`：用 `PaliGemma.img` 的同一组参数（`openpi.models.siglip.Module`，So400m/14，`pool_type="none"`，bf16 计算）。pi05_base 的 `PaliGemma/img/*` 共 414.8M 参数，导出到 `.cache/siglip_pi05_base.npz`。每帧存 256 个 token 平均池化后的 1152 维向量（`encoder_norm` 之后），fp16。投影头 `head` 是线性的，所以 2048 维池化向量就是它的仿射变换，不另存。
- 4×4 空间网格没有存：全部约 400 万张图会占 147 GB，第一版用不到；需要时重算大约 40 分钟。
- `scripts/m1_features.py`，16 个进程（每卡 2 个），约 1.5 小时。每条 episode 一个 npz，`outputs/features/<来源>/<suite>/<任务>/<episode>.npz`，共 9.1 GB。动作按"这一帧之后执行的动作"对齐：HDF5 和 Minhao 的帧在动作之后，所以第 t 帧配 `actions[t+1]`；gxllll 的帧在动作之前，配 `actions[t]`。Minhao 续写的第 0 帧是分叉点的观测（`history_<t>` 的最后一帧），第 1 到 L 帧是续写。
- 子任务标签的帧号照 GOAL 直接当帧号用。标签按 `states[t]` 算，而 `obs[t]` 对应 `states[t+1]`，差 1 步（0.05 秒），远小于 F1 的容差。

### 划分

`lib/crit/data.py` 的 `split_of`，`lib/crit/bank.py` 的 `role_of`：

| 角色 | HDF5 / Minhao | gxllll | 用途 |
| --- | --- | --- | --- |
| train | 训练任务的 demo 0–39 | 训练任务、rank % 5 ∈ {2, 3, 4} | 梯度更新 |
| val | 训练任务的 demo 40–44 | 训练任务、rank % 5 == 1 | 阈值标定、选超参（"在训练任务上标定"） |
| test_seen | 训练任务的 demo 45–49 | 训练任务、rank % 5 == 0 | 见过的任务 |
| test_unseen | S1、S2、O1、O2 的全部 | S1、S2、O1、O2 的全部 | 没见过的任务 |

gxllll 没有示范编号和初始状态编号，所以训练任务的失败回合按任务内 `episode_index` 顺序的 rank 划分：每 5 条留 1 条给 test_seen（AUC 的负类），1 条给 val。

### 特征缓存的验收（11:55 UTC）

- `scripts/m1_manifest.py` → `outputs/features/manifest.json`：HDF5 6,500 条（1,007,618 帧）、gxllll 1,200 条（396,000 帧）、Minhao 9,000 条续写和 1,500 段历史，6 项检查全部通过。合并后的特征库在 `outputs/features/bank/`（2,066,436 帧，9.5 GB；Minhao 续写每条多存一帧分叉点）。
- 单元测试：`tests/test_split.py`（留出任务和 demo 45–49 不在训练集里，检查特征库每条记录的角色和训练采样器实际用到的全部 episode）、`tests/test_labels.py`（6,500 条示范的子任务边界都在 (0, T) 内；特征库里的标签和原始标签一致）、`tests/test_metrics.py`。结果见 M3 一节的测试记录。

## M2 训练（2026-12-02 11:40–13:15 UTC，d5f44）

### 网络和损失（`lib/crit/models.py`、`lib/crit/train.py`）

- φ(o_t, a_{t:t+H})：俯视和腕部 SigLIP 特征（2×1152）→ 1024 维；动作块 H = 16 步 × 7 → 256 维；拼起来过 3 层 MLP，输出 256 维单位向量。ψ(g)：目标帧的两路特征过 3 层 MLP，输出 256 维单位向量。f = s·⟨φ, ψ⟩，s 是学出来的尺度（主模型最后 48.3，`outputs/models/critic/train_log.jsonl`）。
- 本体状态做成可选输入（`use_state`，有掩码，姿态换成旋转矩阵的两列，避免轴角在 π 附近跳变）；在第一版特征库上，val 没有差别（F1 0.929 对 0.929，`outputs/eval/dev/_v1/metrics_critic_state.json`），主模型不用。
- 动作块训练时以 0.3 的概率换成"无动作"标记，所以 critic 也能不带动作读出。进度、边界、AUC 用不带动作的读出（gxllll 失败全是 π0 的动作、成功全是人的示范，带动作会混进来源信息）；`critic@act` 是带动作的读出，单列。分叉排序一律带动作。
- 四项损失，权重都是 1：
  1. **InfoNCE**：同一轨迹 Δ ~ Geom(1 − γ) 之后的帧，γ = 0.995，按 episode 长度截断；batch 1024，HDF5、gxllll、Minhao 续写各占 0.6、0.2、0.2，正反两个方向的交叉熵。
  2. **子目标正样本**：HDF5 锚点 t 之后的下一个子任务结束帧，取同任务另一条训练示范的同一个边界（测试时就是这种情况）；同任务同一子目标的目标帧互相不当负样本。最后一个子任务之后的帧，以示范的最后一帧为"下一个边界"。
  3. **动作对比**：Minhao 同一分叉点的 6 条续写，目标是同任务一条训练示范的最后一个子目标帧，对 6 条做 softmax，所有 `success_any` 为真的都算正样本；6 条结果全同的分叉点跳过（训练里 960 个分叉点有 514 个可用）。
  4. **成功概率头**：V(o_t, a, g_final) ∈ (−1, 1)，目标 γ^{T−1−t}·r_T，r = +1（HDF5、成功续写）/ −1（gxllll、失败续写），MSE。
- 30,000 步，AdamW，学习率 3e-4（OneCycle），dropout 0.1，每张卡约 7 分钟。每 1,000 步在 val 上记一次各项损失：`outputs/models/<名字>/train_log.jsonl`，配置在 `config.json`，权重 `model.pt`。

### 基线和消融

| 名字 | 做法 |
| --- | --- |
| `time` | t/T；边界按参照示范的相对时间换算 |
| `progress_reg` | 同样的输入（图像特征、动作块、参照示范的最后子目标帧）回归子任务进度，只用 HDF5 训练示范，MSE |
| `siglip_cos` | 两路 SigLIP 特征和参照子目标帧的余弦相似度（取平均），读出方式和 critic 一样在 val 上选 |
| `value_dgac` | 只训成功概率头（DGAC 的价值目标），边界按参照示范在各边界处的价值来判 |
| `critic_no_act` / `critic_no_sub` / `critic_no_val` | 去掉动作对比项 / 子目标正样本 / 成功概率头 |

### 过程中改过的地方（按时间）

1. **第一版（`outputs/models/_v0_discounted/`）**：子目标正样本只取边界前 Δ ~ Geom(0.05) 步的锚点，读出用"分数超过阈值就算到达"。val 上边界 F1@10 只有 0.34，比 SigLIP 余弦（0.47）还低。画出 f(o_t, g_k) 的曲线（`.cache/profiles_critic.png`）：分数在 g_k 所在的整段都高，过了边界才掉下去，下一个子目标的分数同时升上来。这和 CRL 的含义一致（f 衡量"g 还在前面、会到达"），所以单个阈值在一段开始时就触发，而不是在到达时。
2. **改成按 GOAL 原文的子目标正样本**（t 之后的下一个边界帧，任何 t 都算）加上"示范最后一帧是最后一个边界"，读出改为**交接（handover）**：参照示范的最后一帧加为终点目标，下一个目标的分数超过此前所有目标的分数 θ 时，判当前子目标已到达；最后一个子目标另外要求它自己的分数曾经超过阈值（GOAL 的阈值读出），否则失败回合只要"往后走了"（比如空手缩回）就会被当成完成。θ 和这个阈值都在 val 上标定，目标是 val 的边界 F1@10 加上 val 的 AUC（val 失败回合是 gxllll rank % 5 == 1，训练任务）。val 上 F1@10 0.929、AUC 0.968。
3. **来源可分性**：线性探针在第 0 帧就能把 gxllll 和 HDF5 完全分开（AUC 1.0，在留出任务上测）。配对渲染查原因：本机 linear 渲染和 HDF5 记录帧（同一状态）本身就能被探针分开（0.93），所以特征校正的目标从"本机渲染"改成"HDF5 记录帧"（`feat_align.npz`，旧的存为 `feat_align_v1_render_target.npz`，旧特征库在 `outputs/features/bank_v1_render_target/`）。同一状态的配对上，探针 AUC 俯视 1.0 → 0.886、腕部 0.998 → 0.603，余弦 0.990 → 0.997。真实首帧仍可分（`outputs/eval/source_probe.json`），因为两边的起始状态本来就不同：gxllll 从基准初始状态等 10 步开始，HDF5 示范第 0 帧已经过了遥操作的前 5 步。40 个任务第 0 帧末端位置平均差 1.0 cm，范围 0.1–2.5 cm（`outputs/eval/start_state_diff.json`）。所以评测里加了两项检查：第 0 帧的分数能不能区分成败（应接近 0.5），以及只用 Minhao 续写（同一渲染器，成败都有）算的 AUC。
4. **没见过的任务上的选择（pseudo-unseen）**：会影响泛化的选择不能拿 S1、S2、O1、O2 来定，所以另训了一组"选择模型"，再从训练里拿掉 4 个训练任务（libero_spatial 1、6，libero_object 0、9），在这 4 个任务上比较（`outputs/eval/pu_selection.json`）。所有变体在这 4 个任务上的 F1@10 都只有 0.10–0.32：
   - 读出：不加阈值、绝对阈值、相对阈值，差别不大；
   - 正则化：dropout 0.3 + weight decay 1e-2、小网络、只用同任务负样本、φ 和 ψ 共用图像嵌入，都没有帮助；
   - 少训：2,000 步的 AUC 0.818（30,000 步是 0.431），F1 0.228；
   - SigLIP 余弦：F1 0.332、AUC 0.809；t/T：F1 0.819。

   主模型仍用 30,000 步（val 最好）；另把 2,000 步的版本（`critic_s2k`，按 pseudo-unseen 的 F1 + AUC 选出）作为变体一起报告。
5. **分叉排序的参照**：只按续写的类型（anchor、噪声、冻结一维、换示范）在训练集上的成功率打分，就能在 val、seen、unseen 上得到 0.83、0.88、0.82。critic 的动作对比项在 514 个分叉点上过拟合（train 配对准确率 0.99，val 0.73，`outputs/models/critic/train_log.jsonl`）。参照数字在 `outputs/eval/fork_rung_prior.json`。试过动作差分统计特征（`act_feats='stats'`），val 0.78–0.79，没有明显好处，主模型不用。

最终模型（全部在 `outputs/models/`）：`critic`、`critic_no_act`、`critic_no_sub`、`critic_no_val`、`value_dgac`、`progress_reg`，变体 `critic_s2k`、`critic_reg`（dropout 0.3、wd 1e-3）；选择实验的模型 `critic_pu*`；`critic_stats*` 是动作特征的尝试。日志在 `logs/m2/`。

## M3 评测（2026-12-02 13:00–13:20 UTC，d5f44）

- `scripts/m3_evaluate.py`（`lib/crit/evaluate.py`、`readout.py`、`metrics.py`）。每个方法一个进程，结果合并到 `outputs/eval/metrics.json`。共 12 项：critic、带动作读出、GOAL 原文的阈值读出（`critic_thr`）、3 个消融、4 个基线、2 个变体（`critic_s2k`、`critic_reg`）。每个方法记录了做评测时的 git 版本（`ce9b4df`，`critic_thr` 是 `ff9473a`；两者的评测代码相同，只差方法表里的一行）。逐条 episode 的进度曲线在 `outputs/eval/curves/`。
- 第 4.4 节的指标全部算了，seen 和 unseen 各一份，另有 val（只用来选择）：
  - 边界 F1（±10、±5 步，按 episode 合并，一对一匹配）；
  - 成败 AUC（最终进度；有成功概率头的另算一份）；
  - 分叉排序（同一分叉点内的成功、失败对，平局记 0.5）；
  - 进度 Spearman（每条示范的平均，另报全部帧合并）；
  - bootstrap 95% 区间各 1,000 次：边界 F1 和 Spearman 按 episode 重采样，AUC 对成功、失败分别重采样，分叉排序按分叉点重采样。
- 另加的检查：
  - 第 0 帧 AUC（分数是否在什么都没发生时就能分开来源）；
  - Minhao 同来源 AUC；
  - 卡住标记（W = 40 步）；
  - 来源探针 `outputs/eval/source_probe.json`；
  - 起始状态差 `outputs/eval/start_state_diff.json`；
  - 分叉排序的扰动类型参照 `outputs/eval/fork_rung_prior.json`；
  - pseudo-unseen 选择实验 `outputs/eval/pu_selection.json`。
- 主要结果（critic 主模型）：
  - 见过的任务：F1@10 0.906 [0.890, 0.924]，AUC 0.968 [0.951, 0.982]，分叉排序 0.672 [0.598, 0.745]；
  - 没见过的任务：F1@10 0.412 [0.370, 0.455]，AUC 0.710 [0.658, 0.761]，分叉排序 0.658 [0.614, 0.703]。
  - G1 达到 2 项（见过的 F1、AUC），没达到 3 项（见过的分叉排序，没见过的 F1、AUC）。
  - GOAL 第 7 节的停止条件只针对见过的任务上全部变体都远低于标准（F1 < 0.5 或 AUC < 0.6），这里没有触发；没达到的几项照实报告并分析，见 REPORT。
- 单元测试：`pytest tests/` 9 项通过，用的是最终特征库（`logs/unit_tests.log`）。

## M4 报告（2026-12-02 13:20–13:45 UTC，d5f44）

- `outputs/report/REPORT.md`，内容：
  - 数据统计和图像统一的核对；
  - 训练曲线 `figures/training_curves.png`；
  - 指标表：critic、基线、消融 × 见过、没见过，外加每个留出任务的拆分和来源检查；
  - 进度曲线示例 `figures/progress_examples.png` 和分数曲线 `figures/score_profiles.png`；
  - 第 0 节 4 个问题的逐条回答和验收对照。
- 表格由 `scripts/m4_report.py` 从 `metrics.json` 生成（`outputs/report/tables.md`），报告里的数字都标了出处文件。
