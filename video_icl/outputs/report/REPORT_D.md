# REPORT_D: a separate demo SigLIP for the human-video models (machine D)

Generated 2026-11-30 22:41:56 UTC on t-20261129224425-xl5lq-worker-0 by `logs/D/scripts/report_D.py`. Task book `GOAL_D.md`; execution record `PROGRESS_D.md`; D's own tables `outputs/report/summary_D.md`. Numbers are successes / trials [Wilson 95% interval, %]; paired tests are two-sided exact McNemar over the (task, init state) pairs. Every number below is read from the files listed in section 8.

## 结论（逐条回答 GOAL_D.md 第 0 节的 5 个问题）

下面的数字都在本报告的表里，括号里注明是第几节；每节的数字由 `logs/D/scripts/report_D.py` 从第 8 节列出的结果文件算出。"x/200" 是 4 个留出任务合计 200 次里成功的次数。配对检验是双侧精确 McNemar，按（任务，初始状态）配对，共 200 对。

**判断标准**（GOAL_D.md 第 8 节）：D 只有一个种子。同一配置跑两遍时，CF-B 是 17/200 对 31/200，差 14 次。所以差距要明显超过 14 次、并且检验显著，才下结论。对照模型自己的两个种子也差得不少（第 2 节"Spread"表）：vid_b 的 h4 是 22 对 42；vid_a 的 h7_d2 是 0 对 42。

**先说配对是干净的**：第 0 步的 loss，vid_a_ds 和 vid_a s42 都是 0.6184，vid_b_ds 和 vid_b s42 都是 1.0389（第 4 节；日志第一行）。第 0 步时 `demo_img` 等于共用的 SigLIP，数据又完全相同（D-M2 的测试 6），所以第一步的前向计算一样。两边只差训练时示范帧走哪个 SigLIP。

### 1. 主问题：不给指令时（h4），独立 SigLIP 的成功率更高吗？h4 和 h5 的差距变大了吗？

**没有可靠的提升。两种初始化的方向还相反。**

- **vid_a 型**（上下文专家随机初始化；第 1、2 节）：
  - h4：vid_a_ds 16/200，vid_a 是 2/200（s42）和 5/200（s43）。配对检验 16 比 2（p = 0.0013），15 比 4（p = 0.019）。
  - h4 − h5：vid_a_ds 是 +5.5 个百分点（16 对 5，p = 0.013）；vid_a 是 −3.5（p = 0.065）和 −2.0（p = 0.34）。差距之差的 bootstrap 95% 区间是 +9.0 [+4.0, +14.5] 和 +7.5 [+2.5, +13.0] 个百分点，都不含 0。
  - 但 h4 只多了 11–14 次，和 CF-B 跑两遍的差距（14 次）一样大，不算明显超过。而且全部来自 S1：S1 是 14/50，vid_a 是 0/50 和 4/50；S2、O1、O2 上这三个模型的 h4 都只有 0–2/50。所以只能说有迹象，不能下"独立 SigLIP 让 h4 变好"的结论。
- **vid_b 型**（上下文专家用 pi05_base 权重；第 1、2 节）：
  - h4：vid_b_ds 9/200，**低于** vid_b 的 22/200（2 比 15，p = 0.0023）和 42/200（8 比 41，p = 2.0e-06）。
  - h4 − h5 反过来了：配对任务的视频（h5）是 36/200，本任务的视频（h4）只有 9/200（p = 1.4e-06）。vid_b 是 −2.0 和 +1.5 个百分点。差距之差是 −11.5 [−18.0, −5.0] 和 −15.0 [−23.5, −7.0] 个百分点。
  - 这个反转也几乎全在 S1 上。S1 给 S2 的 demo_00 是 34/50，给 S1 自己的 demo_01、demo_02 是 35/50、27/50，给 S1 自己的 demo_00 只有 7/50。给指令时也一样：h3 44/50，h1 6/50。可见成功与否主要看给的是哪一条视频，和视频是不是本任务的关系不大。离线探针在同一处也是这个顺序：S1 上 demo_00 的 MAE 最高（0.1187），换成 S2 的视频是 0.1123，换成 demo_01 是 0.1074（`outputs/eval/vid_b_ds/s42/probe.json`；第 3 节）。
- 6 个模型的 O1 在所有条件下都是 0/50。

### 2. 模型是否更依赖视频？（离线探针，不给指令，把视频换成配对任务的；第 3 节）

**vid_b 型明显更依赖视频，vid_a 型和对照差不多。两种都没有读出"做哪个任务"。**

- **动作变化**（4 个任务平均）：
  - vid_b_ds 0.0241，vid_b 是 0.0015 和 0.0010，大 16–24 倍。闭环结果也一致：vid_b_ds 只要没有视频就几乎全败，h6 0/200（vid_b 是 34 和 51，p = 1.2e-10 和 8.9e-16），h2 1/200（vid_b 是 30 和 40）。
  - vid_a_ds 0.0256，vid_a 是 0.0183 和 0.0285，在对照两个种子之间。所以 vid_a 本来就读视频（它在训练任务上 h4 是 93–97%），独立 SigLIP 没有让它读得更多。
- **误差增加**（MAE(配对任务的视频) − MAE(本任务的视频)）：
  - vid_a_ds +0.0025（S1 +0.0072，S2 +0.0028），是 6 个模型里唯一为正的。vid_a 是 −0.0012 和 −0.0020。
  - vid_b_ds −0.0006，vid_b 是 −0.0002 和 −0.0000。
  - 按 GOAL.md 8.6 的读法："换成配对任务的视频后，误差明显变大"才算读出了任务。vid_a_ds 的 +0.0025 只占 MAE（0.1165）的 2%，算不上明显；其余 5 个都没有变大。
- **分任务**：vid_b 的两个种子在 4 个任务上都只有 0.0008–0.0027。其余 4 个模型的动作变化都集中在 Spatial 两个任务（S1、S2 是 0.03–0.07），Object 两个任务只有 0.0006–0.0025。也就是说，Object 留出任务的视频，6 个模型都几乎没读。
- 打乱帧序几乎没有影响（0.0004–0.0010），6 个模型都不看帧的顺序。

### 3. 有没有代价？（第 1、2、4 节）

- **训练任务门槛**：都通过（h1 至少 140/200）。
  - vid_a_ds 191/200，vid_a 是 189 和 197（p = 0.8、0.11），没有代价。
  - vid_b_ds 187/200，vid_b 是 198 和 191。对 s42 是 1 比 12（p = 0.0034），对 s43 不显著（p = 0.45）。少 4–11 次，在跑与跑的波动量级之内。
- **给指令时（h1，留出任务）**：
  - vid_a_ds 18/200，vid_a 是 1 和 9（p = 7.6e-05、0.12），没有代价。
  - vid_b_ds 9/200，**明显低于** vid_b 的 26 和 42（p = 0.00049、1.1e-06）。vid_b 给指令但不给视频（h2）是 30 和 40，vid_b_ds 只有 1：它离开视频就不会做，而 S1 的 demo_00 偏偏对它不管用。这是 vid_b 型的实际代价。作为参照，只给指令的 B0 是 20/200（GOAL.md 第 9 节；A 复制的 `outputs/baselines/b0`，见 `outputs/baselines/SOURCES.md`）。
- **每步时间**：vid_a_ds 3.29 s，vid_a 3.29 / 3.28 s。vid_b_ds 4.37 s，vid_b 4.36 / 4.34 s。vid_b_ds 的 p10 是 4.34 s，和 vid_b 的 4.35、4.34 s 相当；它的中位数里还含 D 自己评测时渲染占卡的约 13 分钟（`PROGRESS_D.md` 11-30 08:50、15:29）。也就是说没有时间代价。原因是对照模型的示范帧本来就要过 SigLIP 并回传梯度，D 只是换了一套权重。
- **显存**（JAX 峰值，每卡）：vid_a 型 16.4 GB 对 14.3 GB（+2.1 GB），vid_b 型 24.2 GB 对 23.0 GB（+1.2 GB），都在 4 张卡上。可训练参数多 414.8M：1660.2M → 2075.0M，3019.1M → 3433.9M（D-M2 测试 1）。
- **训练 loss**：最后一步 vid_a_ds 0.0626，vid_a 0.0634 / 0.0618；vid_b_ds 0.0483，vid_b 0.0479 / 0.0404（第 4 节）。

### 4. 两种上下文专家初始化下结论一致吗？

**不一致。**

- vid_a 型（随机初始化）：h4 小幅上升（16 对 2、5），h4 − h5 的差距变成正的，但幅度在跑与跑的波动之内，探针的动作变化也没有变大。
- vid_b 型（pi05_base 权重）：独立 SigLIP 让模型变得离不开视频（探针变化 0.024 对 0.001；h2、h6 几乎为 0）。但 h4 和 h1 变差，h5 反而远高于 h4。
- 两者共同的地方：
  - 训练任务上都能只靠视频认出任务（h4：185/200、191/200；第 1 节门槛表）；
  - 都只对 Spatial 的视频有反应，Object 的视频几乎不读（第 3 节）；
  - 留出任务上成功与否主要看给的是哪一条视频（第 1 节 h7，第 3 节 same_task_other）。
- 所以在这个设置下，无论哪种初始化，独立的示范 SigLIP 都没能让模型从没见过的人手视频里认出要做哪个任务。

### 5. 和机器人示范的情况一致吗？（第 5 节；qkjhj 的 `cf_a2_demo_siglip`，结果在 `contextflow_pi05/` 下）

**方向一致。独立 SigLIP 让示范图像对动作的影响变大了，但成功率没有可靠的提升，模型主要还是靠示范里的其他信息。**

- **闭环**：c1（给示范）145/200，CF-A' 是 138/200。配对 41 比 34，p = 0.49，不显著。分任务：S1 19 对 35，S2 41 对 30，O1 37 对 25，O2 48 对 48。c2（屏蔽示范）7/200，c3（配对任务的示范）0/200，说明它很依赖示范（`contextflow_pi05/outputs/eval/cf_a2_demo_siglip_19999/{task,none,mismatch}`）。
- **探针**（`contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt`）：
  - 示范图像换成别的任务的：动作变化 S1 0.0056、O1 0.0014、O2 0.0017。CF-A' 是 0.0003–0.0006。S1 上大了约一个数量级，O1、O2 上大 2–6 倍，算是开始读图像了，但幅度仍小。
  - 对比：示范的状态和动作序列换成别的任务的，变化是 0.045–0.107；屏蔽示范是 0.133–0.144。
  - 误差：换图像后 MAE 只在 S1 增加 0.0026（0.1091 → 0.1117）；O1 −0.0001，O2 +0.0003。
- **和 D 对照**：两边都是"独立 SigLIP 让示范图像的影响变大"：
  - 机器人示范：0.0003–0.0006 → 0.0014–0.0056；
  - vid_b 型：0.001 → 0.024；
  - vid_a 型：对照本来就是 0.018–0.029，没有变大。

  两边都没有换来可以归功于读示范图像的、可靠的成功率提升：CF-A' 型 p = 0.49；vid_a 型多 11–14 次，在波动之内；vid_b 型变差。不同的是，机器人示范里还有状态和动作序列可依赖，图像只是辅助（读得少）；人手视频示范里只有图像，vid_b_ds 就离不开视频了，但它从视频里读到的东西不能推广到留出任务。

### 局限

- D 每个模型只有一个种子（42）。和对照的差别，除了 vid_b 型的 h2 和 h6，都在跑与跑的波动量级上。
- 留出任务的成功几乎全在 S1 上（O1 全是 0），所以"合计 200 次"的比较实际上主要比的是 S1 的 50 次。
- 评测用的固定视频 demo_00 对一些模型偏偏不管用（vid_b_ds、vid_a s43 在 S1 上，demo_00 比 demo_01、demo_02 差很多；第 1 节 h4、h7）。所以 h4 对 h5 这个主比较，受单条视频的影响很大。

## 1. Results: held-out tasks (h1-h7) and training-task gate

**Overview** (totals over the 4 tasks; per-task numbers with intervals follow)

| model | h1 | h2 | h3 | h4 | h5 | h6 | h7_d1 | h7_d2 | gate h1 (train tasks) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 18/200 | 8/200 | 5/200 | 16/200 | 5/200 | 3/200 | 16/200 | 17/200 | 191/200 |
| vid_a s42 | 1/200 | 0/200 | 6/200 | 2/200 | 9/200 | 0/200 | 1/200 | 0/200 | 189/200 |
| vid_a s43 | 9/200 | 7/200 | 14/200 | 5/200 | 9/200 | 5/200 | 34/200 | 42/200 | 197/200 |
| vid_b_ds | 9/200 | 1/200 | 46/200 | 9/200 | 36/200 | 0/200 | 36/200 | 29/200 | 187/200 |
| vid_b s42 | 26/200 | 30/200 | 32/200 | 22/200 | 26/200 | 34/200 | 17/200 | 26/200 | 198/200 |
| vid_b s43 | 42/200 | 40/200 | 43/200 | 42/200 | 39/200 | 51/200 | 48/200 | 41/200 | 191/200 |

**h1** (task's video + instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 15/50 [19, 44] | 1/50 [0, 10] | 0/50 [0, 7] | 2/50 [1, 13] | 18/200 = 9.0% [5.8, 13.8] |
| vid_a s42 | 0/50 [0, 7] | 1/50 [0, 10] | 0/50 [0, 7] | 0/50 [0, 7] | 1/200 = 0.5% [0.1, 2.8] |
| vid_a s43 | 3/50 [2, 16] | 0/50 [0, 7] | 0/50 [0, 7] | 6/50 [6, 24] | 9/200 = 4.5% [2.4, 8.3] |
| vid_b_ds | 6/50 [6, 24] | 2/50 [1, 13] | 0/50 [0, 7] | 1/50 [0, 10] | 9/200 = 4.5% [2.4, 8.3] |
| vid_b s42 | 22/50 [31, 58] | 0/50 [0, 7] | 0/50 [0, 7] | 4/50 [3, 19] | 26/200 = 13.0% [9.0, 18.4] |
| vid_b s43 | 28/50 [42, 69] | 9/50 [10, 31] | 0/50 [0, 7] | 5/50 [4, 21] | 42/200 = 21.0% [15.9, 27.2] |

**h2** (no demo + instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 8/50 [8, 29] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 8/200 = 4.0% [2.0, 7.7] |
| vid_a s42 | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| vid_a s43 | 7/50 [7, 26] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 7/200 = 3.5% [1.7, 7.0] |
| vid_b_ds | 1/50 [0, 10] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 1/200 = 0.5% [0.1, 2.8] |
| vid_b s42 | 22/50 [31, 58] | 0/50 [0, 7] | 0/50 [0, 7] | 8/50 [8, 29] | 30/200 = 15.0% [10.7, 20.6] |
| vid_b s43 | 35/50 [56, 81] | 4/50 [3, 19] | 0/50 [0, 7] | 1/50 [0, 10] | 40/200 = 20.0% [15.0, 26.1] |

**h3** (paired task's video + instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 3/50 [2, 16] | 0/50 [0, 7] | 0/50 [0, 7] | 2/50 [1, 13] | 5/200 = 2.5% [1.1, 5.7] |
| vid_a s42 | 6/50 [6, 24] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 6/200 = 3.0% [1.4, 6.4] |
| vid_a s43 | 10/50 [11, 33] | 0/50 [0, 7] | 0/50 [0, 7] | 4/50 [3, 19] | 14/200 = 7.0% [4.2, 11.4] |
| vid_b_ds | 44/50 [76, 94] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 46/200 = 23.0% [17.7, 29.3] |
| vid_b s42 | 24/50 [35, 61] | 5/50 [4, 21] | 0/50 [0, 7] | 3/50 [2, 16] | 32/200 = 16.0% [11.6, 21.7] |
| vid_b s43 | 28/50 [42, 69] | 8/50 [8, 29] | 0/50 [0, 7] | 7/50 [7, 26] | 43/200 = 21.5% [16.4, 27.7] |

**h4** (task's video, no instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 14/50 [17, 42] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 16/200 = 8.0% [5.0, 12.6] |
| vid_a s42 | 0/50 [0, 7] | 2/50 [1, 13] | 0/50 [0, 7] | 0/50 [0, 7] | 2/200 = 1.0% [0.3, 3.6] |
| vid_a s43 | 4/50 [3, 19] | 0/50 [0, 7] | 0/50 [0, 7] | 1/50 [0, 10] | 5/200 = 2.5% [1.1, 5.7] |
| vid_b_ds | 7/50 [7, 26] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 9/200 = 4.5% [2.4, 8.3] |
| vid_b s42 | 13/50 [16, 40] | 1/50 [0, 10] | 0/50 [0, 7] | 8/50 [8, 29] | 22/200 = 11.0% [7.4, 16.1] |
| vid_b s43 | 12/50 [14, 37] | 9/50 [10, 31] | 0/50 [0, 7] | 21/50 [29, 56] | 42/200 = 21.0% [15.9, 27.2] |

**h5** (paired task's video, no instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 4/50 [3, 19] | 0/50 [0, 7] | 0/50 [0, 7] | 1/50 [0, 10] | 5/200 = 2.5% [1.1, 5.7] |
| vid_a s42 | 9/50 [10, 31] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 9/200 = 4.5% [2.4, 8.3] |
| vid_a s43 | 7/50 [7, 26] | 0/50 [0, 7] | 0/50 [0, 7] | 2/50 [1, 13] | 9/200 = 4.5% [2.4, 8.3] |
| vid_b_ds | 34/50 [54, 79] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 36/200 = 18.0% [13.3, 23.9] |
| vid_b s42 | 16/50 [21, 46] | 1/50 [0, 10] | 0/50 [0, 7] | 9/50 [10, 31] | 26/200 = 13.0% [9.0, 18.4] |
| vid_b s43 | 10/50 [11, 33] | 7/50 [7, 26] | 0/50 [0, 7] | 22/50 [31, 58] | 39/200 = 19.5% [14.6, 25.5] |

**h6** (no demo, no instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 3/50 [2, 16] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 3/200 = 1.5% [0.5, 4.3] |
| vid_a s42 | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| vid_a s43 | 5/50 [4, 21] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 5/200 = 2.5% [1.1, 5.7] |
| vid_b_ds | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| vid_b s42 | 22/50 [31, 58] | 0/50 [0, 7] | 0/50 [0, 7] | 12/50 [14, 37] | 34/200 = 17.0% [12.4, 22.8] |
| vid_b s43 | 19/50 [26, 52] | 4/50 [3, 19] | 0/50 [0, 7] | 28/50 [42, 69] | 51/200 = 25.5% [20.0, 32.0] |

**h7_d1** (task's demo_01, no instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 12/50 [14, 37] | 2/50 [1, 13] | 0/50 [0, 7] | 2/50 [1, 13] | 16/200 = 8.0% [5.0, 12.6] |
| vid_a s42 | 0/50 [0, 7] | 1/50 [0, 10] | 0/50 [0, 7] | 0/50 [0, 7] | 1/200 = 0.5% [0.1, 2.8] |
| vid_a s43 | 31/50 [48, 74] | 0/50 [0, 7] | 0/50 [0, 7] | 3/50 [2, 16] | 34/200 = 17.0% [12.4, 22.8] |
| vid_b_ds | 35/50 [56, 81] | 0/50 [0, 7] | 0/50 [0, 7] | 1/50 [0, 10] | 36/200 = 18.0% [13.3, 23.9] |
| vid_b s42 | 10/50 [11, 33] | 1/50 [0, 10] | 0/50 [0, 7] | 6/50 [6, 24] | 17/200 = 8.5% [5.4, 13.2] |
| vid_b s43 | 11/50 [13, 35] | 11/50 [13, 35] | 0/50 [0, 7] | 26/50 [39, 65] | 48/200 = 24.0% [18.6, 30.4] |

**h7_d2** (task's demo_02, no instruction)

| model | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| vid_a_ds | 15/50 [19, 44] | 0/50 [0, 7] | 0/50 [0, 7] | 2/50 [1, 13] | 17/200 = 8.5% [5.4, 13.2] |
| vid_a s42 | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| vid_a s43 | 39/50 [65, 87] | 0/50 [0, 7] | 0/50 [0, 7] | 3/50 [2, 16] | 42/200 = 21.0% [15.9, 27.2] |
| vid_b_ds | 27/50 [40, 67] | 1/50 [0, 10] | 0/50 [0, 7] | 1/50 [0, 10] | 29/200 = 14.5% [10.3, 20.0] |
| vid_b s42 | 17/50 [22, 48] | 1/50 [0, 10] | 0/50 [0, 7] | 8/50 [8, 29] | 26/200 = 13.0% [9.0, 18.4] |
| vid_b s43 | 10/50 [11, 33] | 9/50 [10, 31] | 0/50 [0, 7] | 22/50 [31, 58] | 41/200 = 20.5% [15.5, 26.6] |

**Training-task gate** (TS1 TS2 TO1 TO2, 50 trials each; the gate is h1 total >= 70%)

| model | cond | TS1 | TS2 | TO1 | TO2 | total |
| --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | h1 | 49/50 [90, 100] | 45/50 [79, 96] | 49/50 [90, 100] | 48/50 [87, 99] | 191/200 = 95.5% [91.7, 97.6] |
| vid_a_ds | h4 | 49/50 [90, 100] | 42/50 [71, 92] | 46/50 [81, 97] | 48/50 [87, 99] | 185/200 = 92.5% [88.0, 95.4] |
| vid_a_ds | h6 | 6/50 [6, 24] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 6/200 = 3.0% [1.4, 6.4] |
| vid_a s42 | h1 | 49/50 [90, 100] | 41/50 [69, 90] | 49/50 [90, 100] | 50/50 [93, 100] | 189/200 = 94.5% [90.4, 96.9] |
| vid_a s42 | h4 | 50/50 [93, 100] | 44/50 [76, 94] | 50/50 [93, 100] | 49/50 [90, 100] | 193/200 = 96.5% [93.0, 98.3] |
| vid_a s42 | h6 | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |
| vid_a s43 | h1 | 50/50 [93, 100] | 47/50 [84, 98] | 50/50 [93, 100] | 50/50 [93, 100] | 197/200 = 98.5% [95.7, 99.5] |
| vid_a s43 | h4 | 49/50 [90, 100] | 40/50 [67, 89] | 50/50 [93, 100] | 48/50 [87, 99] | 187/200 = 93.5% [89.2, 96.2] |
| vid_a s43 | h6 | 14/50 [17, 42] | 0/50 [0, 7] | 35/50 [56, 81] | 48/50 [87, 99] | 97/200 = 48.5% [41.7, 55.4] |
| vid_b_ds | h1 | 50/50 [93, 100] | 41/50 [69, 90] | 47/50 [84, 98] | 49/50 [90, 100] | 187/200 = 93.5% [89.2, 96.2] |
| vid_b_ds | h4 | 50/50 [93, 100] | 44/50 [76, 94] | 48/50 [87, 99] | 49/50 [90, 100] | 191/200 = 95.5% [91.7, 97.6] |
| vid_b_ds | h6 | 1/50 [0, 10] | 12/50 [14, 37] | 12/50 [14, 37] | 0/50 [0, 7] | 25/200 = 12.5% [8.6, 17.8] |
| vid_b s42 | h1 | 50/50 [93, 100] | 48/50 [87, 99] | 50/50 [93, 100] | 50/50 [93, 100] | 198/200 = 99.0% [96.4, 99.7] |
| vid_b s42 | h4 | 50/50 [93, 100] | 44/50 [76, 94] | 49/50 [90, 100] | 49/50 [90, 100] | 192/200 = 96.0% [92.3, 98.0] |
| vid_b s42 | h6 | 47/50 [84, 98] | 23/50 [33, 60] | 46/50 [81, 97] | 11/50 [13, 35] | 127/200 = 63.5% [56.6, 69.9] |
| vid_b s43 | h1 | 50/50 [93, 100] | 44/50 [76, 94] | 50/50 [93, 100] | 47/50 [84, 98] | 191/200 = 95.5% [91.7, 97.6] |
| vid_b s43 | h4 | 50/50 [93, 100] | 48/50 [87, 99] | 50/50 [93, 100] | 50/50 [93, 100] | 198/200 = 99.0% [96.4, 99.7] |
| vid_b s43 | h6 | 50/50 [93, 100] | 42/50 [71, 92] | 50/50 [93, 100] | 48/50 [87, 99] | 190/200 = 95.0% [91.0, 97.3] |

## 2. Paired tests: separate demo SigLIP against the shared one

Same condition, D model first: only first = pairs where only the D model succeeded.

| D model | control | cond | D | control | only D | only control | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | vid_a s42 | h1 | 18/200 | 1/200 | 18 | 1 | 7.6e-05 |
| vid_a_ds | vid_a s42 | h4 | 16/200 | 2/200 | 16 | 2 | 0.0013 |
| vid_a_ds | vid_a s42 | h5 | 5/200 | 9/200 | 3 | 7 | 0.34 |
| vid_a_ds | vid_a s42 | h6 | 3/200 | 0/200 | 3 | 0 | 0.25 |
| vid_a_ds | vid_a s43 | h1 | 18/200 | 9/200 | 18 | 9 | 0.12 |
| vid_a_ds | vid_a s43 | h4 | 16/200 | 5/200 | 15 | 4 | 0.019 |
| vid_a_ds | vid_a s43 | h5 | 5/200 | 9/200 | 4 | 8 | 0.39 |
| vid_a_ds | vid_a s43 | h6 | 3/200 | 5/200 | 2 | 4 | 0.69 |
| vid_b_ds | vid_b s42 | h1 | 9/200 | 26/200 | 3 | 20 | 0.00049 |
| vid_b_ds | vid_b s42 | h4 | 9/200 | 22/200 | 2 | 15 | 0.0023 |
| vid_b_ds | vid_b s42 | h5 | 36/200 | 26/200 | 20 | 10 | 0.099 |
| vid_b_ds | vid_b s42 | h6 | 0/200 | 34/200 | 0 | 34 | 1.2e-10 |
| vid_b_ds | vid_b s43 | h1 | 9/200 | 42/200 | 7 | 40 | 1.1e-06 |
| vid_b_ds | vid_b s43 | h4 | 9/200 | 42/200 | 8 | 41 | 2.0e-06 |
| vid_b_ds | vid_b s43 | h5 | 36/200 | 39/200 | 29 | 32 | 0.8 |
| vid_b_ds | vid_b s43 | h6 | 0/200 | 51/200 | 0 | 51 | 8.9e-16 |

Run-to-run spread for scale: the same CF-B configuration trained twice gave 17/200 and 31/200 (GOAL_D.md 8). D has one seed, so a difference counts only if it is clearly larger than that and the test is significant.

**Spread between the controls' two seeds** (same configuration, seeds 42 and 43; held-out totals, McNemar s42 vs s43 over the 200 pairs)

| control | h1 | h2 | h3 | h4 | h5 | h6 | h7_d1 | h7_d2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a | 1 vs 9 (p 0.021) | 0 vs 7 (p 0.016) | 6 vs 14 (p 0.057) | 2 vs 5 (p 0.45) | 9 vs 9 (p 1) | 0 vs 5 (p 0.062) | 1 vs 34 (p 2.1e-09) | 0 vs 42 (p 4.5e-13) |
| vid_b | 26 vs 42 (p 0.029) | 30 vs 40 (p 0.19) | 32 vs 43 (p 0.14) | 22 vs 42 (p 0.0066) | 26 vs 39 (p 0.066) | 34 vs 51 (p 0.027) | 17 vs 48 (p 6.5e-05) | 26 vs 41 (p 0.036) |

**Training-task gate, D against the controls** (h1 and h4 on TS1 TS2 TO1 TO2, 200 pairs)

| D model | control | cond | D | control | only D | only control | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | vid_a s42 | h1 | 191/200 | 189/200 | 9 | 7 | 0.8 |
| vid_a_ds | vid_a s42 | h4 | 185/200 | 193/200 | 5 | 13 | 0.096 |
| vid_a_ds | vid_a s43 | h1 | 191/200 | 197/200 | 2 | 8 | 0.11 |
| vid_a_ds | vid_a s43 | h4 | 185/200 | 187/200 | 12 | 14 | 0.85 |
| vid_b_ds | vid_b s42 | h1 | 187/200 | 198/200 | 1 | 12 | 0.0034 |
| vid_b_ds | vid_b s42 | h4 | 191/200 | 192/200 | 5 | 6 | 1 |
| vid_b_ds | vid_b s43 | h1 | 187/200 | 191/200 | 6 | 10 | 0.45 |
| vid_b_ds | vid_b s43 | h4 | 191/200 | 198/200 | 1 | 8 | 0.039 |

**Gap h4 - h5 and h4 - h6 (no instruction: task's video against the paired task's video / no demo)**

| model | h4 | h5 | h6 | h4 - h5 (pts) | p (h4 vs h5) | h4 - h6 (pts) | p (h4 vs h6) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 16/200 | 5/200 | 3/200 | +5.5 | 0.013 | +6.5 | 0.00098 |
| vid_a s42 | 2/200 | 9/200 | 0/200 | -3.5 | 0.065 | +1.0 | 0.5 |
| vid_a s43 | 5/200 | 9/200 | 5/200 | -2.0 | 0.34 | +0.0 | 1 |
| vid_b_ds | 9/200 | 36/200 | 0/200 | -13.5 | 1.4e-06 | +4.5 | 0.0039 |
| vid_b s42 | 22/200 | 26/200 | 34/200 | -2.0 | 0.56 | -6.0 | 0.043 |
| vid_b s43 | 42/200 | 39/200 | 51/200 | +1.5 | 0.74 | -4.5 | 0.22 |

Difference of the gaps (D minus control), paired bootstrap over the 200 (task, init state) pairs, 10,000 resamples, 95% interval, in percentage points:

| D model | control | (h4 - h5) D - control | (h4 - h6) D - control |
| --- | --- | --- | --- |
| vid_a_ds | vid_a s42 | +9.0 [+4.0, +14.5] | +5.5 [+1.5, +9.5] |
| vid_a_ds | vid_a s43 | +7.5 [+2.5, +13.0] | +6.5 [+2.0, +11.5] |
| vid_b_ds | vid_b s42 | -11.5 [-18.0, -5.0] | +10.5 [+5.0, +16.5] |
| vid_b_ds | vid_b s43 | -15.0 [-23.5, -7.0] | +9.0 [+2.0, +16.5] |

## 3. Offline probe: does the model read the video? (GOAL.md 8.6, no instruction)

Mean over S1 S2 O1 O2 (24 query frames each). change = mean |a - a_true| of the first 5 predicted actions (7 dims, env units) against the prediction with the task's true video; MAE = against the recorded actions.

| model | MAE true | other_task: change | other_task: MAE - MAE true | masked: change | masked: MAE - MAE true | shuffled: change | same_task_other: change | with instruction, other_task: change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 0.1165 | 0.0256 | +0.0025 | 0.1477 | +0.0547 | 0.0004 | 0.0016 | 0.0256 |
| vid_a s42 | 0.1283 | 0.0183 | -0.0012 | 0.1994 | +0.0916 | 0.0006 | 0.0052 | 0.0171 |
| vid_a s43 | 0.1144 | 0.0285 | -0.0020 | 0.0883 | +0.0151 | 0.0005 | 0.0187 | 0.0251 |
| vid_b_ds | 0.1150 | 0.0241 | -0.0006 | 0.0969 | +0.0263 | 0.0007 | 0.0132 | 0.0214 |
| vid_b s42 | 0.1124 | 0.0015 | -0.0002 | 0.0569 | +0.0081 | 0.0007 | 0.0015 | 0.0015 |
| vid_b s43 | 0.1036 | 0.0010 | -0.0000 | 0.0162 | -0.0000 | 0.0010 | 0.0010 | 0.0010 |

Per task, no instruction, other_task change / MAE increase:

- vid_a_ds: S1 0.0598 / +0.0072; S2 0.0412 / +0.0028; O1 0.0006 / -0.0000; O2 0.0007 / +0.0000
- vid_a s42: S1 0.0319 / -0.0014; S2 0.0402 / -0.0032; O1 0.0007 / -0.0001; O2 0.0006 / +0.0000
- vid_a s43: S1 0.0381 / -0.0030; S2 0.0710 / -0.0058; O1 0.0025 / -0.0000; O2 0.0023 / +0.0006
- vid_b_ds: S1 0.0398 / -0.0064; S2 0.0543 / +0.0043; O1 0.0011 / -0.0000; O2 0.0014 / -0.0004
- vid_b s42: S1 0.0018 / -0.0006; S2 0.0027 / -0.0000; O1 0.0008 / -0.0001; O2 0.0008 / -0.0001
- vid_b s43: S1 0.0012 / -0.0001; S2 0.0013 / +0.0001; O1 0.0009 / +0.0001; O2 0.0008 / -0.0001

## 4. Training cost

| model | last step | loss at 0 / 10k / last | s/step median [p10, p90] | wall hours | JAX peak GB / GPU | log |
| --- | --- | --- | --- | --- | --- | --- |
| vid_a_ds | 19950 | 0.6184 / 0.0840 / 0.0626 | 3.29 [3.27, 3.34] | 18.5 | 16.4 | logs/D/train_vid_a_ds_s42.log |
| vid_a s42 | 19950 | 0.6184 / 0.0851 / 0.0634 | 3.29 [3.28, 3.29] | 18.3 | 14.3 | logs/vid_a/s42/train.log |
| vid_a s43 | 19950 | 0.9269 / 0.0852 / 0.0618 | 3.28 [3.28, 3.29] | 18.3 | 14.3 | logs/vid_a/s43/train.log |
| vid_b_ds | 19950 | 1.0389 / 0.0760 / 0.0483 | 4.37 [4.34, 4.43] | 24.5 | 24.2 | logs/D/train_vid_b_ds_s42.log |
| vid_b s42 | 19950 | 1.0389 / 0.0762 / 0.0479 | 4.36 [4.35, 4.41] | 24.4 | 23.0 | logs/vid_b/train_s42.log |
| vid_b s43 | 19950 | 0.3938 / 0.0679 / 0.0404 | 4.34 [4.34, 4.37] | 24.2 | 23.0 | logs/vid_b/train_s43.log |

Curves: `outputs/report/train_curves_REPORT_D.png`.

s/step: wall seconds per step between log lines (data loading and checkpointing included, first line of each start left out). All six run on 4 H20 GPUs with batch 32; D's machine also ran D's mid-training checks on GPUs 2-3 for a short time (PROGRESS_D.md).

## 5. Robot demonstrations: cf_a2_demo_siglip against CF-A' (cf_a2)

| model / condition | S1 | S2 | O1 | O2 | total |
| --- | --- | --- | --- | --- | --- |
| cf_a2 c1 | 35/50 [56, 81] | 30/50 [46, 72] | 25/50 [37, 63] | 48/50 [87, 99] | 138/200 = 69.0% [62.3, 75.0] |
| cf_a2_demo_siglip c1 | 19/50 [26, 52] | 41/50 [69, 90] | 37/50 [60, 84] | 48/50 [87, 99] | 145/200 = 72.5% [65.9, 78.2] |
| cf_a2_demo_siglip c2 | 7/50 [7, 26] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 7/200 = 3.5% [1.7, 7.0] |
| cf_a2_demo_siglip c3 | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/50 [0, 7] | 0/200 = 0.0% [0.0, 1.9] |

Paired c1, cf_a2_demo_siglip vs cf_a2: only cf_a2_demo_siglip 41, only cf_a2 34, p = 0.49.

Demo probe (embodied_icl's demo_probe_a2.py with the cf_a2_demo_siglip checkpoint; `change` of the first 5 actions when the demo images come from the other task). CF-A': 0.0003-0.0006 (`contextflow_pi05/outputs/report/CFA2.md`).

```
cf_a2_demo_siglip O2: true demo: MAE 0.0780, change 0.0000 | images from other task: MAE 0.0783, change 0.0017 | states+actions from other task: MAE 0.0981, change 0.0452 | no demo (masked): MAE 0.1520, change 0.1406
cf_a2_demo_siglip S1: true demo: MAE 0.1091, change 0.0000 | images from other task: MAE 0.1117, change 0.0056 | states+actions from other task: MAE 0.1306, change 0.1073 | no demo (masked): MAE 0.1487, change 0.1329
cf_a2_demo_siglip O1: true demo: MAE 0.1017, change 0.0000 | images from other task: MAE 0.1016, change 0.0014 | states+actions from other task: MAE 0.1212, change 0.0464 | no demo (masked): MAE 0.1823, change 0.1436
```

contextflow_pi05/PROGRESS.md, automatic entry: present

> ## 2026-11-30 02:22:12 cf_a2_demo_siglip (CF-A' with a separate demo SigLIP) step 19999 evaluated (auto: logs/after_a2_demo_siglip.sh)
> - training loss 0.6464 (step 0) -> 0.0630 (step 19950); log logs/train_cf_a2_demo_siglip.log
> - c1 (demo task): S1 19/50, S2 41/50, O1 37/50, O2 48/50 = 145/200; outputs/eval/cf_a2_demo_siglip_19999/task/
> - c2 (demo none): S1 7/50, S2 0/50, O1 0/50, O2 0/50 = 7/200; outputs/eval/cf_a2_demo_siglip_19999/none/
> - c3 (demo mismatch): S1 0/50, S2 0/50, O1 0/50, O2 0/50 = 0/200; outputs/eval/cf_a2_demo_siglip_19999/mismatch/
> - for comparison cf_a2 c1: S1 35, S2 30, O1 25, O2 48 = 138/200 (outputs/report/CFA2.md)
> - demo probe (outputs/report/demo_probe_cf_a2_demo_siglip.txt; cf_a2: images from the other task change 0.0003-0.0006):
>   - cf_a2_demo_siglip O2: true demo: MAE 0.0780, change 0.0000 | images from other task: MAE 0.0783, change 0.0017 | states+actions from other task: MAE 0.0981, change 0.0452 | no demo (masked): MAE 0.1520, change 0.1406
>   - cf_a2_demo_siglip S1: true demo: MAE 0.1091, change 0.0000 | images from other task: MAE 0.1117, change 0.0056 | states+actions from other task: MAE 0.1306, change 0.1073 | no demo (masked): MAE 0.1487, change 0.1329
>   - cf_a2_demo_siglip O1: true demo: MAE 0.1017, change 0.0000 | images from other task: MAE 0.1016, change 0.0014 | states+actions from other task: MAE 0.1212, change 0.0464 | no demo (masked): MAE 0.1823, change 0.1436

## 6. Settings of the compared models

- state/M3_SETTINGS: time_utc: 2026-11-29 19:09:26 ...
- state/M3_SETTINGS_B: absent
- state/M3_SETTINGS_C: absent
- state/A_DONE: time_utc: 2026-11-30 22:21:59 ...
- state/B_DONE: time_utc: 2026-11-30 21:48:53 ...
- state/D_DONE: time_utc: 2026-11-30 21:34:18 ...
- vid_a_ds: demo_frames 16, demo_siglip True, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 42, prompt_dropout 0.5, host t-20261129224425-xl5lq-worker-0 (`outputs/checkpoints/vid_a_ds/s42/train_config.json`, last of 1 lines)
- vid_a s42: demo_frames 16, demo_siglip False, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 42, prompt_dropout 0.5, host t-20261126001512-qkjhj-worker-0 (`outputs/checkpoints/vid_a/s42/train_config.json`, last of 1 lines)
- vid_a s43: demo_frames 16, demo_siglip False, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 43, prompt_dropout 0.5, host t-20261126001512-qkjhj-worker-0 (`outputs/checkpoints/vid_a/s43/train_config.json`, last of 1 lines)
- vid_b_ds: demo_frames 16, demo_siglip True, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 42, prompt_dropout 0.5, host t-20261129224425-xl5lq-worker-0 (`outputs/checkpoints/vid_b_ds/s42/train_config.json`, last of 1 lines)
- vid_b s42: demo_frames 16, demo_siglip False, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 42, prompt_dropout 0.5, host t-20261129233922-d9r42-worker-0 (`outputs/checkpoints/vid_b/s42/train_config.json`, last of 1 lines)
- vid_b s43: demo_frames 16, demo_siglip False, demo_siglip_grad True, freeze_siglip False, fsdp 4, batch 32, steps 20000, seed 43, prompt_dropout 0.5, host t-20261129233922-d9r42-worker-0 (`outputs/checkpoints/vid_b/s43/train_config.json`, last of 1 lines)

## 7. Loader problems

- none

## 8. Files

- vid_a_ds: `outputs/eval/vid_a_ds/s42/{held,train}`, probe `.../probe.json`
- vid_a s42: `outputs/eval/vid_a/s42/{held,train}`, probe `.../probe.json`
- vid_a s43: `outputs/eval/vid_a/s43/{held,train}`, probe `.../probe.json`
- vid_b_ds: `outputs/eval/vid_b_ds/s42/{held,train}`, probe `.../probe.json`
- vid_b s42: `outputs/eval/vid_b/s42/{held,train}`, probe `.../probe.json`
- vid_b s43: `outputs/eval/vid_b/s43/{held,train}`, probe `.../probe.json`
- robot demos: `contextflow_pi05/outputs/eval/{cf_a2_19999,cf_a2_demo_siglip_19999}/...`, `contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt`, `contextflow_pi05/outputs/report/CFA2.md`, `contextflow_pi05/PROGRESS.md`
- numbers of this report: `outputs/report/REPORT_D.json`; conclusions: `outputs/report/REPORT_D_conclusions.md`

