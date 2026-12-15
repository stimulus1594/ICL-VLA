先列设计上的不同（GOAL.md 第 1、5、6 节），再列实际执行中的不同。

**和论文 ContextFlow（arXiv:2609.06852）、和 CF-A'（`contextflow_pi05` 的配置 `cf_a2`）的不同**

| 项目 | 论文 | CF-A' | 本实验（vid_a / vid_b；机器 C 的 vid_*_robot） |
| --- | --- | --- | --- |
| 示范内容 | 机器人的状态、动作和图像 | 状态 128 步、动作 128 步、图像（2 路相机 × 8 帧） | 只有像素，一路 16 帧。人手版：LIBERO-Ego 头戴视角视频（VR 采集，MANO 手渲染，640×480、62.5 Hz，resize_with_pad 到 224）。机器 C：机器人俯视相机 |
| 示范 token | 图像 + 状态 + 动作 | 2 × 32 图像 + 32 状态 + 32 动作 = 128 | 64 个图像 token（一个图像压缩器：4 层、64 query、宽 1024、16 头、16 个时间位置编码） |
| SigLIP | 参与训练 | 只从当前图像拿梯度，示范帧截断梯度 | 当前图像和示范帧都回传梯度（`demo_siglip_grad`） |
| 训练时的指令 | 总是给 | 总是给 | 每个样本以 0.5 的概率去掉（vid_a：文字为空；vid_b：`Task: , State: ...`） |
| 上下文专家 | 随机初始化，MLP 4096 | 随机初始化，MLP 4096 | vid_a 同 CF-A'；vid_b 用 pi05_base 的权重，Gemma 2B（同 CF-B） |
| 当前状态 | 动作专家里的连续 token | 动作专家里的连续 token | vid_a 同 CF-A'；vid_b 离散成文字写进前缀（同 CF-B、B0） |
| 动作专家 | 训练 | pi05_base，冻结，LoRA rank 32 | 同 CF-A' |
| 评测时的示范 | 本任务的机器人示范 | LeRobot 编号最小的那条机器人示范 | 本任务 LIBERO-Ego 的 demo_00（h7 用 demo_01、demo_02）；机器 C 用 CF-A' 那条机器人示范的俯视画面 |
| 不给示范的条件 | 训练时没有 | 训练时没有（c2 是分布外输入） | 训练时也没有：h2、h6、r2、r6 屏蔽全部示范 token，模型训练时从没见过 |
| 评测渲染 | 没有说明 | 只在 O1、O2 上用纹理颜色修正 | 4 个留出任务和门槛的 4 个训练任务都用修正（`eicl.cf_colorspace_eval`） |
| 种子 | 没有说明 | 只训了一次 | vid_a、vid_b：种子 42、43；vid_a_robot、vid_b_robot：种子 42 |
| 训练时的随机选择 | 没有说明 | 示范选择不设种子，数据顺序用 torch shuffle | 示范选择和指令 dropout 用 `np.random.default_rng([seed, epoch, 帧])`，数据顺序由 (seed, epoch) 决定 |
| 训练配方 | 20k 步，batch 32（按 CF-A' 的复现） | 20k 步，batch 32，cosine 1000 / 2.5e-5 → 2.5e-6，AdamW 裁剪 1.0，不用 EMA | 相同 |

**和已有结果（GOAL.md 第 9 节）对比时要注意**
- 渲染方式不同：B0、B1 的 4 个任务都用原始渲染；CF-A' 只在 O1、O2 上用修正；本实验 4 个任务都用修正。B0、B1 在 O1、O2 上用修正渲染重测过，变化都在噪声内：B0 从 0 和 2 变成 0 和 4，学习率 2.5e-5 的 B1 从 14 和 34 变成 11 和 37（`outputs/baselines/b0`、`b1` 对 `b0_colorfix`、`b1_colorfix`）。
- 和 B0、B1、CF-A' 的配对检验按（任务, 初始状态）配对。已有结果只有一次运行，所以和每个种子配对时用的是同一组 200 次；两个种子合并检验时它被用了两次，正文里引用的是每个种子单独的检验。
- 论文的数字是把百分比换算成 50 次里的成功次数（GOAL.md 第 9 节，抄在 `outputs/baselines/paper_contextflow.json`），没有逐次结果，所以没有做检验。

**执行中的不同**
- A 的 GPU 到 11-30 02:28 才空出来（另一个会话的 cf_a2_demo_siglip 训练和评测，GOAL_D.md 第 1 节写明了这件事）。A 的冒烟测试 02:28 开始，vid_a 02:49 开训，比 B、C 晚约 7 小时（时间见 `outputs/report/timeline_A.json`）。只是时间晚了，设置和 B、C 完全相同。
- 8.7 的中途检查和训练共用了卡：A 在 GPU 3、7 上，B 在 GPU 0、4 上（见 summary_B.md）。检查期间训练变慢，A 是 4.4–5.7 s/步（`outputs/report/train_logs.json` 里 vid_a 第 10200、10300 步的 step_time），B 是 5–8.6 s/步（summary_B.md），检查结束后就恢复了，除了多花这点时间，对训练没有影响。
- A 和 D 的机器上，EGL 设备顺序和 CUDA 顺序不同（D 08:50 发现；A 上 8 个都测了：EGL 0→物理卡 6，1→7，2→4，3→5，4→2，5→3，6→0，7→1，见 `outputs/report/egl_map_A.json`；B、C 的机器没有测）。所以评测进程的渲染不在它做推理的那张卡上。各机器 M0 的渲染自检都覆盖了全部 8 个 EGL 设备，画面一致，结果不受影响。
- C 的 GPU 2 在多个评测进程同时启动时会渲染出空白画面，那些进程直接失败了，没有产生结果文件。C 评测时避开了 GPU 2，失败的格子在其他卡上重跑（summary_C.md 第 1 节）。A 评测前，每张卡同时起 4 个渲染进程检查过，8 张卡都正常（`logs/vid_a/egl_multi_*.txt`）。
- 所有结果文件都由 `vid_eval check` 核对过：50 次、初始状态 0–49、seed 7、replan 5、示范和条件对应、config、checkpoint、渲染修正。A、B、C 都是 0 个问题：A 和 C 的核对结果在 `outputs/report/check_vid_*_{held,train}.json`，B 的在 `outputs/eval/vid_b/s{42,43}/{held,train}_check.json`（每个种子 32 + 12 个文件）。
