# RoboTwin 探针：失败可视化

Zero-WAM 官方模型，每个场景同一初始状态独立试 4 次。每个视频：左边 2×2 是 4 次尝试的头部相机（右下小图是腕部相机），右上是脚本专家的示范（帧率不同，只作参考），右下是末端高度和夹爪开合曲线。表里的“人工标注”是逐次看视频后的判断（只标了每次都失败的场景，定义和统计见同目录的 README.md）；“自动提示”由末端轨迹算出，只是线索，有的不对。

## 各任务的抓取统计（全部 10 个场景 × 4 次）

| 任务 | 成功的尝试：每只手臂夹爪闭合次数 | 失败的尝试 | 第一次抓的位置离专家（成功 / 失败，cm） |
|---|---|---|---|
| beat_block_hammer | 1.0（16 个样本） | 2.7（24 个样本） | 1.8 / 2.2 |
| blocks_ranking_rgb | 2.1（22 个样本） | 3.8（58 个样本） | 2.1 / 2.6 |
| handover_block | 1.0（4 个样本） | 2.4（76 个样本） | 3.6 / 4.9 |
| move_can_pot | 1.3（3 个样本） | 2.6（37 个样本） | 3.8 / 9.0 |
| place_a2b_left | 1.0（12 个样本） | 2.6（28 个样本） | 1.9 / 8.8 |
| place_phone_stand | 1.0（15 个样本） | 2.0（25 个样本） | 1.7 / 1.8 |
| place_shoe | 1.2（12 个样本） | 2.8（28 个样本） | 2.4 / 2.7 |
| stack_blocks_two | 1.5（46 个样本） | 2.7（22 个样本） | 2.2 / 2.8 |

## beat_block_hammer

**seed_50005**：4 次都失败，4 次失败轨迹平均相距 2.8 cm（本任务 1 个这样的场景之一）。指令：Grab the medium-sized metal hammer and use it to hit

视频：[beat_block_hammer__seed_50005__always_fail.mp4](beat_block_hammer__seed_50005__always_fail.mp4)　关键帧：[beat_block_hammer__seed_50005__always_fail_keyframes.png](beat_block_hammer__seed_50005__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】夹起锤子举到木块上方，锤头没对准木块；第 31 帧张开后锤子斜落在木块左边。成功条件是锤头和木块水平距离 2 cm 内且接触 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】同第 1 次（4 次轨迹平均相距 2.8 cm） | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50001**：时成时败：成功 2 次、失败 2 次。指令：Grab the medium-sized metal hammer, then strike the block.

视频：[beat_block_hammer__seed_50001__mixed.mp4](beat_block_hammer__seed_50001__mixed.mp4)　关键帧：[beat_block_hammer__seed_50001__mixed_keyframes.png](beat_block_hammer__seed_50001__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | - | 右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 成功 | - | 成功 |
| 3 | 失败 | - | 右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 成功 | - | 成功 |

## blocks_ranking_rgb

**seed_50007**：4 次都失败，4 次失败轨迹平均相距 11.9 cm（本任务 3 个这样的场景之一）。指令：Arrange red block, green block, and blue block in a row using the right arm, the right arm, and the left arm, keeping the left-to-right order.

视频：[blocks_ranking_rgb__seed_50007__always_fail.mp4](blocks_ranking_rgb__seed_50007__always_fail.mp4)　关键帧：[blocks_ranking_rgb__seed_50007__always_fail_keyframes.png](blocks_ranking_rgb__seed_50007__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】右手第 51 帧夹绿色方块，第 55 帧抬起时方块留在桌上，空手继续去排队 | 左臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】同第 1 次，最后一排缺绿色 | 左臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 3 | 失败 | 【空抓或途中掉落】同第 1 次 | 右臂夹爪闭合了 7 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 4 | 失败 | 【多步顺序/对齐错】三块都放了，但没对齐，结束时右手仍闭合 | 右臂夹爪闭合了 4 次（成功的尝试平均 2.1 次），前面的抓取没成 |

**seed_50004**：4 次都失败，4 次失败轨迹平均相距 13.6 cm（本任务 3 个这样的场景之一）。指令：red block, then green block, and finally blue block should be placed in a row from left to right.

视频：[blocks_ranking_rgb__seed_50004__always_fail.mp4](blocks_ranking_rgb__seed_50004__always_fail.mp4)　关键帧：[blocks_ranking_rgb__seed_50004__always_fail_keyframes.png](blocks_ranking_rgb__seed_50004__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【多步顺序/对齐错】第 113 帧一排接近正确但不在容差内，之后又被碰乱 | 左臂最后一次抓之后几乎没抬起（0.3 cm）；右臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 2 | 失败 | 【多步顺序/对齐错】三块都移动了，没对齐 | 右臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【多步顺序/对齐错】三块都移动了，没对齐 | 右臂夹爪闭合了 7 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 4 | 失败 | 【多步顺序/对齐错】顺序错（绿、蓝、红） | 右臂夹爪闭合了 7 次（成功的尝试平均 2.1 次），前面的抓取没成 |

**seed_50003**：4 次都失败，4 次失败轨迹平均相距 14.1 cm（本任务 3 个这样的场景之一）。指令：Place red block first, set green block beside it, and complete the row by positioning blue block.

视频：[blocks_ranking_rgb__seed_50003__always_fail.mp4](blocks_ranking_rgb__seed_50003__always_fail.mp4)　关键帧：[blocks_ranking_rgb__seed_50003__always_fail_keyframes.png](blocks_ranking_rgb__seed_50003__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【多步顺序/对齐错】没对齐，结束时左手仍闭合 | 左臂夹爪闭合了 7 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】绿色方块没夹起，继续做后面的步骤，绿色被漏掉 | 左臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 4 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 3 | 失败 | 【多步顺序/对齐错】没对齐，结束时左手仍闭合 | 左臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 4 | 失败 | 【多步顺序/对齐错】顺序错（绿、蓝、红） | 左臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成 |

**seed_50001**：时成时败：成功 2 次、失败 2 次。指令：Position red block, green block, and blue block on a surface from left to right in the order red, green, blue.

视频：[blocks_ranking_rgb__seed_50001__mixed.mp4](blocks_ranking_rgb__seed_50001__mixed.mp4)　关键帧：[blocks_ranking_rgb__seed_50001__mixed_keyframes.png](blocks_ranking_rgb__seed_50001__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | - | 左臂夹爪闭合了 4 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 4 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.1 cm） |
| 2 | 成功 | - | 成功 |
| 3 | 失败 | - | 左臂夹爪闭合了 5 次（成功的尝试平均 2.1 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 2.1 次），前面的抓取没成 |
| 4 | 成功 | - | 成功 |

## handover_block

**seed_50002**：4 次都失败，4 次失败轨迹平均相距 11.8 cm（本任务 8 个这样的场景之一）。指令：Pass the red block from the left to the right.

视频：[handover_block__seed_50002__always_fail.mp4](handover_block__seed_50002__always_fail.mp4)　关键帧：[handover_block__seed_50002__always_fail_keyframes.png](handover_block__seed_50002__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】交接完成，右手松开后方块离开画面 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.5 cm） |
| 2 | 失败 | 【运到了，放置不到位】交接完成，右手在目标旁松开，方块倒下；右手重抓躺倒的方块，没救回来 | 左臂夹爪闭合了 4 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】同第 2 次 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】同第 2 次 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50004**：4 次都失败，4 次失败轨迹平均相距 13.8 cm（本任务 8 个这样的场景之一）。指令：Set the red block on the blue pad gently.

视频：[handover_block__seed_50004__always_fail.mp4](handover_block__seed_50004__always_fail.mp4)　关键帧：[handover_block__seed_50004__always_fail_keyframes.png](handover_block__seed_50004__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓取时碰倒/推走】左手接近时把方块碰倒，空夹后双臂照样做交接动作 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】方块立着，但在目标旁边 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】开始时方块被碰出画面，双臂照样做交接动作 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（1.7 cm） |
| 4 | 失败 | 【运到了，放置不到位】方块在目标旁倒下 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.1 cm） |

**seed_50007**：4 次都失败，4 次失败轨迹平均相距 15.1 cm（本任务 8 个这样的场景之一）。指令：Grip the red block with the left arm and transfer it.

视频：[handover_block__seed_50007__always_fail.mp4](handover_block__seed_50007__always_fail.mp4)　关键帧：[handover_block__seed_50007__always_fail_keyframes.png](handover_block__seed_50007__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】交接后方块掉在桌子中间，左手重抓，没到目标 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.1 cm） |
| 2 | 失败 | 【抓取时碰倒/推走】左手第一次抓时方块已经倾倒，双臂继续交接，方块最终平躺 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【空抓或途中掉落】交接时方块掉落并离开画面 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】右手松开时方块在目标附近倒下 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50009**：4 次都失败，4 次失败轨迹平均相距 15.4 cm（本任务 8 个这样的场景之一）。指令：Use the left arm to grab the red block.

视频：[handover_block__seed_50009__always_fail.mp4](handover_block__seed_50009__always_fail.mp4)　关键帧：[handover_block__seed_50009__always_fail_keyframes.png](handover_block__seed_50009__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】方块立着，但离目标约 10 cm | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.3 cm） |
| 2 | 失败 | 【运到了，放置不到位】右手松开时方块倒下 | 左臂夹爪闭合了 4 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】方块立在目标外，左手重抓后倒下 | 左臂第一次抓的位置离专家 7.3 cm（成功的尝试平均 3.6 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.8 cm） |
| 4 | 失败 | 【抓取时碰倒/推走】左手抓时方块倾倒，最终平躺 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50010**：4 次都失败，4 次失败轨迹平均相距 16.1 cm（本任务 8 个这样的场景之一）。指令：Grab the red block, transfer it, and set it on blue.

视频：[handover_block__seed_50010__always_fail.mp4](handover_block__seed_50010__always_fail.mp4)　关键帧：[handover_block__seed_50010__always_fail_keyframes.png](handover_block__seed_50010__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】交接时方块掉落，平躺 | 右臂第一次抓的位置离专家 7.7 cm（成功的尝试平均 3.6 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】方块立在桌子中间、目标外，左手重抓后倒下 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.3 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】左手第一次接近时把方块碰倒，双臂继续做交接动作 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 4 | 失败 | 【空抓或途中掉落】交接没接住，方块歪在画面上方 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50005**：4 次都失败，4 次失败轨迹平均相距 16.9 cm（本任务 8 个这样的场景之一）。指令：Take the red block and move it to the pad.

视频：[handover_block__seed_50005__always_fail.mp4](handover_block__seed_50005__always_fail.mp4)　关键帧：[handover_block__seed_50005__always_fail_keyframes.png](handover_block__seed_50005__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】右手松开后方块平躺在目标旁 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.2 cm） |
| 2 | 失败 | 【运到了，放置不到位】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂第一次抓的位置离专家 9.0 cm（成功的尝试平均 3.6 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】左手到达前方块直立（第 10–13 帧），第 14–16 帧被碰倒；双臂继续做交接动作 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂第一次抓的位置离专家 9.3 cm（成功的尝试平均 3.6 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 4 | 失败 | 【抓取时碰倒/推走】左手接近时把方块碰倒，之后方块离开画面 | 左臂第一次抓的位置离专家 18.2 cm（成功的尝试平均 3.6 cm）；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50001**：4 次都失败，4 次失败轨迹平均相距 17.1 cm（本任务 8 个这样的场景之一）。指令：Hand over the red block to the right arm.

视频：[handover_block__seed_50001__always_fail.mp4](handover_block__seed_50001__always_fail.mp4)　关键帧：[handover_block__seed_50001__always_fail_keyframes.png](handover_block__seed_50001__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】右手松开时方块倒下，重抓后立在目标旁 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【抓取时碰倒/推走】左手第一次接近时把方块碰倒 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.2 cm） |
| 3 | 失败 | 【运到了，放置不到位】方块立在桌子中间，左手重抓后歪在目标附近 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.3 cm） |
| 4 | 失败 | 【运到了，放置不到位】右手松开时方块倒下，重抓后立在目标旁 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.3 cm） |

**seed_50000**：4 次都失败，4 次失败轨迹平均相距 17.7 cm（本任务 8 个这样的场景之一）。指令：Pick the red block with the left arm and transfer to the right.

视频：[handover_block__seed_50000__always_fail.mp4](handover_block__seed_50000__always_fail.mp4)　关键帧：[handover_block__seed_50000__always_fail_keyframes.png](handover_block__seed_50000__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓取时碰倒/推走】左手到达时把方块碰倒（第 13–16 帧），双臂继续做交接动作 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【抓取时碰倒/推走】左手接近时把方块碰倒，双臂继续做交接动作 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.4 cm） |
| 3 | 失败 | 【空抓或途中掉落】交接后方块掉落，平躺在右下方 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（1.5 cm）；右臂夹爪闭合了 4 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【无法判断】左手闭合时看不到方块，后来方块立在离目标很远的地方 | 左臂第一次抓的位置离专家 14.9 cm（成功的尝试平均 3.6 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50006**：时成时败：成功 1 次、失败 3 次。指令：Use the left arm to grab the red block.

视频：[handover_block__seed_50006__mixed.mp4](handover_block__seed_50006__mixed.mp4)　关键帧：[handover_block__seed_50006__mixed_keyframes.png](handover_block__seed_50006__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | - | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 4 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.8 cm） |
| 2 | 失败 | - | 左臂夹爪闭合了 4 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 成功 | - | 成功 |
| 4 | 失败 | - | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

## move_can_pot

**seed_50000**：4 次都失败，4 次失败轨迹平均相距 5.5 cm（本任务 8 个这样的场景之一）。指令：Use the right arm to lift the red can with orange label and place it near the cylindrical kitchenpot with flat edges

视频：[move_can_pot__seed_50000__always_fail.mp4](move_can_pot__seed_50000__always_fail.mp4)　关键帧：[move_can_pot__seed_50000__always_fail_keyframes.png](move_can_pot__seed_50000__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】腕部相机里夹爪合在罐子旁边，第 24 帧空着抬起，罐子仍立着 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【抓取时碰倒/推走】夹爪把罐子往右推出画面（第 14–52 帧） | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 3 | 失败 | 【抓取时碰倒/推走】第一次接近时罐子被碰倒 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【抓取时碰倒/推走】第一次闭合时（第 15–18 帧）罐子被推出画面 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50002**：4 次都失败，4 次失败轨迹平均相距 6.9 cm（本任务 8 个这样的场景之一）。指令：Move the sauce can with ingredient information beside the grey kitchenpot with dark circle inside after lifting it

视频：[move_can_pot__seed_50002__always_fail.mp4](move_can_pot__seed_50002__always_fail.mp4)　关键帧：[move_can_pot__seed_50002__always_fail_keyframes.png](move_can_pot__seed_50002__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓取时碰倒/推走】第一次闭合后罐子侧倒在画面左边缘 | 左臂第一次抓的位置离专家 15.9 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】第一次闭合没夹到，罐子仍立着；之后闭着的夹爪把罐子推到锅后面，直到结束没再张开 | 左臂第一次抓的位置离专家 16.6 cm（成功的尝试平均 3.8 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】第一次闭合后罐子被推出画面 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】第一次闭合包住罐子但没提起来；第 2、3 次抓取把罐子碰歪、甩到锅后面 | 左臂第一次抓的位置离专家 16.0 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 4 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm） |

**seed_50008**：4 次都失败，4 次失败轨迹平均相距 7.0 cm（本任务 8 个这样的场景之一）。指令：Use the left arm to take the yellow and brown sauce can to the silver kitchenpot with black grips

视频：[move_can_pot__seed_50008__always_fail.mp4](move_can_pot__seed_50008__always_fail.mp4)　关键帧：[move_can_pot__seed_50008__always_fail_keyframes.png](move_can_pot__seed_50008__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】夹爪合在罐子顶部，滑脱，罐子仍立着 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm） |
| 2 | 失败 | 【无法判断】第 10–12 帧锅从画面消失，腕部相机突然对着后墙，像是手臂突跳或仿真异常 | 左臂第一次抓的位置离专家 23.9 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 3 | 失败 | 【抓取时碰倒/推走】夹爪落在罐盖上闭合，罐子随即倾倒 | 左臂第一次抓的位置离专家 9.5 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】在罐子上方很高处闭合（空中），罐子没动；之后罐子被推出画面 | 左臂第一次抓的位置离专家 20.1 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50007**：4 次都失败，4 次失败轨迹平均相距 7.6 cm（本任务 8 个这样的场景之一）。指令：Grab the metal can with plastic lid, shift it, and place it close to the blue cylinder pot with smooth lid

视频：[move_can_pot__seed_50007__always_fail.mp4](move_can_pot__seed_50007__always_fail.mp4)　关键帧：[move_can_pot__seed_50007__always_fail_keyframes.png](move_can_pot__seed_50007__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】夹爪合在罐子侧面，没夹住，手臂空着移到锅旁 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】同第 1 次 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【空抓或途中掉落】同第 1 次 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】同第 1 次 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50005**：4 次都失败，4 次失败轨迹平均相距 8.6 cm（本任务 8 个这样的场景之一）。指令：Pick the cylindrical can brown round top with the left arm and relocate it near the cooking kitchenpot with sturdy handles

视频：[move_can_pot__seed_50005__always_fail.mp4](move_can_pot__seed_50005__always_fail.mp4)　关键帧：[move_can_pot__seed_50005__always_fail_keyframes.png](move_can_pot__seed_50005__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】闭合位置离专家只差 1.0 cm，但罐子滑脱，没被提起 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】在罐盖上方闭合，没夹到，罐子仍立着 | 左臂第一次抓的位置离专家 9.9 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 3 | 失败 | 【抓取时碰倒/推走】在罐子上方约 12 cm 处空中闭合，手臂离开时把罐子碰歪，随后空着到锅旁张开 | 左臂第一次抓的位置离专家 13.3 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】在空中闭合，罐子仍立着 | 左臂第一次抓的位置离专家 15.6 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50003**：4 次都失败，4 次失败轨迹平均相距 9.0 cm（本任务 8 个这样的场景之一）。指令：Take the cylindrical sauce can with the left arm, place it near the black kitchenpot with round lid

视频：[move_can_pot__seed_50003__always_fail.mp4](move_can_pot__seed_50003__always_fail.mp4)　关键帧：[move_can_pot__seed_50003__always_fail_keyframes.png](move_can_pot__seed_50003__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓取时碰倒/推走】在罐子上方空中闭合，下降时把罐子碰倒（第 24–34 帧），罐子侧躺 | 左臂第一次抓的位置离专家 20.4 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【抓取时碰倒/推走】抓取时罐子倾斜，之后侧躺在锅旁 | 左臂第一次抓的位置离专家 8.0 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】抓取时罐子倾倒，最终侧躺在画面左边缘 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【抓取时碰倒/推走】空中闭合后，罐子在第 22–26 帧被推出画面 | 左臂第一次抓的位置离专家 13.8 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50004**：4 次都失败，4 次失败轨迹平均相距 10.2 cm（本任务 8 个这样的场景之一）。指令：Place the sauce can with printed design next to the black kitchenpot with round lid

视频：[move_can_pot__seed_50004__always_fail.mp4](move_can_pot__seed_50004__always_fail.mp4)　关键帧：[move_can_pot__seed_50004__always_fail_keyframes.png](move_can_pot__seed_50004__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】第一次抓取把罐子碰倒，但策略重新抓起并把它立在锅左边（第 80 帧），位置不在容差内 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.3 cm） |
| 2 | 失败 | 【抓取时碰倒/推走】第一次在空中闭合，随后罐子被碰歪；之后一直在起点附近反复抓，结束时还握着 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】夹起罐子运到锅左边放下，罐子随后倒下 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】夹起罐子（夹歪了）运到锅旁，松开后罐子侧躺 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.3 cm） |

**seed_50006**：4 次都失败，4 次失败轨迹平均相距 14.2 cm（本任务 8 个这样的场景之一）。指令：Use the left arm to lift the brown and yellow cylindrical sauce can and place it near the pots for boiling and cooking

视频：[move_can_pot__seed_50006__always_fail.mp4](move_can_pot__seed_50006__always_fail.mp4)　关键帧：[move_can_pot__seed_50006__always_fail_keyframes.png](move_can_pot__seed_50006__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓取时碰倒/推走】抓取时罐子倾倒（第 22–28 帧），侧躺 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | 【抓取时碰倒/推走】在离罐子 12.8 cm 处空中闭合，手臂把罐子甩到锅后方 | 左臂第一次抓的位置离专家 12.8 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm） |
| 3 | 失败 | 【抓取时碰倒/推走】第一次接近时罐子被碰倒 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 4 | 失败 | 【抓取时碰倒/推走】第一次接近时罐子被碰倒 | 左臂第一次抓的位置离专家 13.7 cm（成功的尝试平均 3.8 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |

**seed_50001**：时成时败：成功 2 次、失败 2 次。指令：Lift the smooth cylindrical sauce can, then place it next to the black kitchenpot with round lid

视频：[move_can_pot__seed_50001__mixed.mp4](move_can_pot__seed_50001__mixed.mp4)　关键帧：[move_can_pot__seed_50001__mixed_keyframes.png](move_can_pot__seed_50001__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | - | 右臂夹爪闭合了 3 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 2 | 失败 | - | 右臂夹爪闭合了 2 次（成功的尝试平均 1.3 次），前面的抓取没成 |
| 3 | 成功 | - | 成功 |
| 4 | 成功 | - | 成功 |

## place_a2b_left

**seed_50006**：4 次都失败，4 次失败轨迹平均相距 4.3 cm（本任务 5 个这样的场景之一）。指令：Use the left arm to move the card box with golden designs to the glass-faced phone's left

视频：[place_a2b_left__seed_50006__always_fail.mp4](place_a2b_left__seed_50006__always_fail.mp4)　关键帧：[place_a2b_left__seed_50006__always_fail_keyframes.png](place_a2b_left__seed_50006__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓错物体】指令要把卡片盒（A）放到手机（B）左边；策略抓手机，放到卡片盒左边，A、B 反了 | 左臂第一次抓的位置离专家 10.6 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【抓错物体】同第 1 次 | 左臂第一次抓的位置离专家 12.4 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【抓错物体】同第 1 次 | 左臂第一次抓的位置离专家 11.2 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【抓错物体】同第 1 次 | 左臂第一次抓的位置离专家 11.8 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.0 cm） |

**seed_50010**：4 次都失败，4 次失败轨迹平均相距 5.6 cm（本任务 5 个这样的场景之一）。指令：Place the white bell left of the black stapler for joining pages using the left arm

视频：[place_a2b_left__seed_50010__always_fail.mp4](place_a2b_left__seed_50010__always_fail.mp4)　关键帧：[place_a2b_left__seed_50010__always_fail_keyframes.png](place_a2b_left__seed_50010__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】指令要把白色铃铛（A）放到订书机左边；第 16 帧夹爪合在铃铛顶上，第 22 帧抬起时铃铛留在桌上，空着到放置点张开 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】同第 1 次，重复 3 轮 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【抓错物体】抓了订书机（B）往左放 | 左臂第一次抓的位置离专家 12.2 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50001**：4 次都失败，4 次失败轨迹平均相距 6.3 cm（本任务 5 个这样的场景之一）。指令：With the right arm, position the rubikscube with smooth square tiles left of the rectangular woodenblock base and attached green triangle

视频：[place_a2b_left__seed_50001__always_fail.mp4](place_a2b_left__seed_50001__always_fail.mp4)　关键帧：[place_a2b_left__seed_50001__always_fail_keyframes.png](place_a2b_left__seed_50001__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓错物体】指令要把魔方（A）放到木块左边；策略搬木块，A、B 反了 | 右臂第一次抓的位置离专家 11.8 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【抓错物体】同第 1 次，木块最后倒了 | 右臂第一次抓的位置离专家 11.8 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【抓错物体】首次闭合离专家 11.8–15.1 cm（同另外 3 次），由位置判断抓的是木块 | 右臂第一次抓的位置离专家 15.1 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【抓错物体】同第 1 次 | 右臂第一次抓的位置离专家 14.8 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.1 cm） |

**seed_50011**：4 次都失败，4 次失败轨迹平均相距 6.3 cm（本任务 5 个这样的场景之一）。指令：Place the rubikscube left of the bell with metallic top and plastic base using the left arm

视频：[place_a2b_left__seed_50011__always_fail.mp4](place_a2b_left__seed_50011__always_fail.mp4)　关键帧：[place_a2b_left__seed_50011__always_fail_keyframes.png](place_a2b_left__seed_50011__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】在魔方旁边闭合（离专家 5.4–6.6 cm），魔方没动；手臂照样到放置点张开，重复 3 轮 | 左臂第一次抓的位置离专家 5.4 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】同第 1 次 | 左臂第一次抓的位置离专家 6.2 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【空抓或途中掉落】同第 1 次 | 左臂第一次抓的位置离专家 6.7 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】同第 1 次 | 左臂第一次抓的位置离专家 6.0 cm（成功的尝试平均 1.9 cm）；左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50009**：4 次都失败，4 次失败轨迹平均相距 12.9 cm（本任务 5 个这样的场景之一）。指令：With the right arm, position the blue dome-shaped bell left of the dark soap bar

视频：[place_a2b_left__seed_50009__always_fail.mp4](place_a2b_left__seed_50009__always_fail.mp4)　关键帧：[place_a2b_left__seed_50009__always_fail_keyframes.png](place_a2b_left__seed_50009__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【抓错物体】指令要把蓝色铃铛（A）放到肥皂左边；策略抓离右手更近的肥皂，放到铃铛左边 | 右臂第一次抓的位置离专家 18.8 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【抓错物体】同第 1 次 | 右臂第一次抓的位置离专家 18.2 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【抓错物体】同第 1 次 | 右臂第一次抓的位置离专家 18.4 cm（成功的尝试平均 1.9 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【抓错物体】同第 1 次 | 右臂第一次抓的位置离专家 16.2 cm（成功的尝试平均 1.9 cm） |

**seed_50000**：时成时败：成功 2 次、失败 2 次。指令：Place the smooth rubikscube with black frame edges to rest left of the rectangular blue playingcards case using the right arm

视频：[place_a2b_left__seed_50000__mixed.mp4](place_a2b_left__seed_50000__mixed.mp4)　关键帧：[place_a2b_left__seed_50000__mixed_keyframes.png](place_a2b_left__seed_50000__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 成功 | - | 成功 |
| 2 | 失败 | - | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | - | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 成功 | - | 成功 |

## place_phone_stand

**seed_50008**：4 次都失败，4 次失败轨迹平均相距 14.1 cm（本任务 4 个这样的场景之一）。指令：Put the black phone atop the curved phonestand with phone slot.

视频：[place_phone_stand__seed_50008__always_fail.mp4](place_phone_stand__seed_50008__always_fail.mp4)　关键帧：[place_phone_stand__seed_50008__always_fail_keyframes.png](place_phone_stand__seed_50008__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】手机靠到支架上（第 24–28 帧），第 32 帧松开后滑到支架前面，没留在槽里 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】同第 1 次，重抓一次后回原位 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 3 | 失败 | 【运到了，放置不到位】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】同第 1 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50001**：4 次都失败，4 次失败轨迹平均相距 14.2 cm（本任务 4 个这样的场景之一）。指令：Take the black and white phone to the dark green holder with clamp.

视频：[place_phone_stand__seed_50001__always_fail.mp4](place_phone_stand__seed_50001__always_fail.mp4)　关键帧：[place_phone_stand__seed_50001__always_fail_keyframes.png](place_phone_stand__seed_50001__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】第 16 帧夹起，第 22 帧手机已掉在桌上，手臂照样到支架处空着张开 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【空抓或途中掉落】张开时手机已平躺在支架前，之后重抓失败 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.0 次），前面的抓取没成；左臂最后一次抓之后几乎没抬起（0.9 cm） |
| 3 | 失败 | 【空抓或途中掉落】同第 2 次 | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 4 | 失败 | 【空抓或途中掉落】同第 2 次 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |

**seed_50009**：4 次都失败，4 次失败轨迹平均相距 15.1 cm（本任务 4 个这样的场景之一）。指令：Move the phone with smooth back panel onto the phonestand with smooth texture.

视频：[place_phone_stand__seed_50009__always_fail.mp4](place_phone_stand__seed_50009__always_fail.mp4)　关键帧：[place_phone_stand__seed_50009__always_fail_keyframes.png](place_phone_stand__seed_50009__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【空抓或途中掉落】第 20 帧夹爪抬起，手机留在桌上；手臂到支架处空着张开，然后回原位 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】手机送到支架处，松开后立在支架前面，没进槽 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.2 cm） |
| 3 | 失败 | 【空抓或途中掉落】同第 1 次 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 4 | 失败 | 【运到了，放置不到位】同第 2 次，之后重抓，结束时还握着 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

**seed_50007**：4 次都失败，4 次失败轨迹平均相距 15.7 cm（本任务 4 个这样的场景之一）。指令：Lift the silver-edged phone onto the small green and silver stand.

视频：[place_phone_stand__seed_50007__always_fail.mp4](place_phone_stand__seed_50007__always_fail.mp4)　关键帧：[place_phone_stand__seed_50007__always_fail_keyframes.png](place_phone_stand__seed_50007__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】手机送到支架处，松开后没留在槽里 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 2 | 失败 | 【运到了，放置不到位】手机最后立在支架旁或后面 | 右臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】同第 2 次 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 4 | 失败 | 【空抓或途中掉落】第 20 帧夹爪抬起，手机留在桌上；手臂到支架处空着张开 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |

**seed_50004**：时成时败：成功 2 次、失败 2 次。指令：Move the phone with smooth glossy screen onto the small green and silver stand.

视频：[place_phone_stand__seed_50004__mixed.mp4](place_phone_stand__seed_50004__mixed.mp4)　关键帧：[place_phone_stand__seed_50004__mixed_keyframes.png](place_phone_stand__seed_50004__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 成功 | - | 成功 |
| 2 | 失败 | - | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 3 | 成功 | - | 成功 |
| 4 | 失败 | - | 左臂夹爪闭合了 2 次（成功的尝试平均 1.0 次），前面的抓取没成 |

## place_shoe

**seed_50011**：4 次都失败，4 次失败轨迹平均相距 3.3 cm（本任务 3 个这样的场景之一）。指令：Use the right arm to lift the sports shoe white and black from the table and set it on the mat

视频：[place_shoe__seed_50011__always_fail.mp4](place_shoe__seed_50011__always_fail.mp4)　关键帧：[place_shoe__seed_50011__always_fail_keyframes.png](place_shoe__seed_50011__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】第 35–37 帧鞋放到垫子上，但左右偏几厘米或转了角度（容差：y 2 cm，四元数每维 0.07）；重抓后更偏，结束时握着鞋在垫子外 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |
| 2 | 失败 | 【运到了，放置不到位】同第 1 次，重抓 2–3 次 | 右臂第一次抓的位置离专家 4.8 cm（成功的尝试平均 2.4 cm）；右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】同第 2 次 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |
| 4 | 失败 | 【运到了，放置不到位】同第 2 次，鞋最后在垫子左边缘 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |

**seed_50008**：4 次都失败，4 次失败轨迹平均相距 17.6 cm（本任务 3 个这样的场景之一）。指令：Lift the white shoe off the table using the left arm and drop it on the mat

视频：[place_shoe__seed_50008__always_fail.mp4](place_shoe__seed_50008__always_fail.mp4)　关键帧：[place_shoe__seed_50008__always_fail_keyframes.png](place_shoe__seed_50008__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】鞋放在垫子外，手臂回原位 | 左臂第一次抓的位置离专家 5.9 cm（成功的尝试平均 2.4 cm） |
| 2 | 失败 | 【运到了，放置不到位】重抓 3 次，鞋最后在垫子边缘或侧翻 | 左臂夹爪闭合了 4 次（成功的尝试平均 1.2 次），前面的抓取没成 |
| 3 | 失败 | 【运到了，放置不到位】鞋在垫子上，但转了角度 | 左臂第一次抓的位置离专家 4.9 cm（成功的尝试平均 2.4 cm） |
| 4 | 失败 | 【运到了，放置不到位】同第 2 次 | 左臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |

**seed_50001**：4 次都失败，4 次失败轨迹平均相距 18.1 cm（本任务 3 个这样的场景之一）。指令：Use the right arm to lift the shoe with curved sole from the table and set it on the mat

视频：[place_shoe__seed_50001__always_fail.mp4](place_shoe__seed_50001__always_fail.mp4)　关键帧：[place_shoe__seed_50001__always_fail_keyframes.png](place_shoe__seed_50001__always_fail_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | 【运到了，放置不到位】鞋在垫子上但位姿不对，重抓 3 次，结束时握着歪掉的鞋 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成；右臂最后一次抓之后几乎没抬起（0.2 cm） |
| 2 | 失败 | 【运到了，放置不到位】放一次就回原位，位姿不对 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 3 | 失败 | 【运到了，放置不到位】同第 2 次 | 抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频） |
| 4 | 失败 | 【运到了，放置不到位】同第 1 次 | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |

**seed_50002**：时成时败：成功 2 次、失败 2 次。指令：With the right arm, grab the shoe for everyday walking from the table and place it on the mat

视频：[place_shoe__seed_50002__mixed.mp4](place_shoe__seed_50002__mixed.mp4)　关键帧：[place_shoe__seed_50002__mixed_keyframes.png](place_shoe__seed_50002__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 成功 | - | 成功 |
| 2 | 失败 | - | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |
| 3 | 成功 | - | 成功 |
| 4 | 失败 | - | 右臂夹爪闭合了 3 次（成功的尝试平均 1.2 次），前面的抓取没成 |

## stack_blocks_two

**seed_50001**：时成时败：成功 2 次、失败 2 次。指令：Place red block in the center, then move green block there and stack green block on red block.

视频：[stack_blocks_two__seed_50001__mixed.mp4](stack_blocks_two__seed_50001__mixed.mp4)　关键帧：[stack_blocks_two__seed_50001__mixed_keyframes.png](stack_blocks_two__seed_50001__mixed_keyframes.png)

| 尝试 | 结果 | 人工标注 | 自动提示 |
|---|---|---|---|
| 1 | 失败 | - | 左臂夹爪闭合了 3 次（成功的尝试平均 1.5 次），前面的抓取没成 |
| 2 | 成功 | - | 成功 |
| 3 | 成功 | - | 成功 |
| 4 | 失败 | - | 左臂夹爪闭合了 3 次（成功的尝试平均 1.5 次），前面的抓取没成 |
