# ICL-VLA · 12 月 22 日单检查点交付

**12 月 17 日 B、C 补充任务**　[两台机器的启动指令与交接](bc_1217/README.md) · [B 视频配对](bc_1217/B/GOAL.md) · [C 索引与执行](bc_1217/C/GOAL.md)。本轮使用开发集，A、D 不用重启。

**2026-12-17 阶段性更新：联合训练及冷启动工程证据已归档，正式闭环验收尚未完成。** 结果与限制见[阶段性结果归档](../joint_video_release_1222/README.md)；权重、训练数据和交接样本仅保留在本地，不上传 GitHub。本轮四台节点协作训练和验收同一份策略。日期均为 2026 年北京时间。

[总任务与日程](GOAL.md) · [张量及文件约定](INTERFACE.md) · [实验依据与取舍](EVIDENCE.md)

| 节点 | 唯一负责范围 | 第一份交付 | 最终交付 |
|---|---|---|---|
| [A](A/GOAL.md) | 主训练器、联合策略、导出与版本管理 | 起点与可导入接口 | 一个完整 checkpoint、运行入口、总验收 |
| [B](B/GOAL.md) | 人手与机器人视频、跨视角配对 | 训练和开发集样本表 | 两类纯视频分别对照 |
| [C](C/GOAL.md) | 视频时段、执行阶段、显式选择 | 标签对齐表和前置状态 | 自动定位、按序号和名称执行 |
| [D](D/GOAL.md) | 失败交互、重试监督、匹配回放 | 真实失败和补偿目标 | 等预算重试与三能力同场景验收 |

## 分发

将本目录原样同步到四台服务器。原有项目有未提交改动时可直接解压离线包到新目录，或在已连接仓库的分发机上执行以下 Bash 命令。这里只读取本轮目录，无需下载历轮 Git LFS 大包。

```bash
set -eo pipefail
git fetch origin main
rev=$(git rev-parse FETCH_HEAD)
stage=$(mktemp -d)
git ls-tree -r --name-only "$rev" -- joint_video_1222 | while IFS= read -r file; do
  mkdir -p "$stage/$(dirname "$file")"
  git show "${rev}:$file" > "$stage/$file"
done
printf '%s\n' "$rev" > "$stage/SOURCE.txt"
cd "$stage/joint_video_1222"
python3 plan.py all
echo "$PWD"
```

四台服务器都以 **joint_video_1222/** 为工作目录。需要原服务器上的数据、LIBERO、OpenPI 和模型。先同时发布四条指令，各台只发布对应的一条。默认节点通过已有共享卷交接，不能相互登录。若不共用卷，按总任务书通过分发机传递同一版本的只读快照。

## A · 联合训练和导出

```text
/goal 负责 12 月 22 日 ICL-VLA 单检查点交付的 A 角色。先读当前目录 GOAL.md、INTERFACE.md、A/GOAL.md，运行 python3 plan.py A。今天优先核实 vid_a_robot/s42/19999，接入 JAX 联合模块和真实动作流，尽快发布可调用接口给 B/C/D。从三机消费冻结快照，训练人手与机器人纯视频、自动和指定子任务、真实失败重试共用的同一策略。持续跟进到候选冻结、独立冷启动、四机验收与交付。禁止拆成多个策略、外接校正器或用留出结果选权重。
```

## B · 双来源视频数据与迁移验收

```text
/goal 负责 12 月 22 日 ICL-VLA 单检查点交付的 B 角色。读当前目录 GOAL.md、INTERFACE.md、B/GOAL.md，运行 python3 plan.py B。立即构造同目标的人手和机器人 RGB 配对、同场景不同目标对照及严格划分，先发布小样再交冻结数据适配器给 A。并行准备纯视频闭环评测。只加载 A 冻结的同一候选，分来源验证正确、错配和无视频条件，出逐条记录及中文报告。跟进到交付，不另训或切换策略。
```

## C · 自动定位与指定执行

```text
/goal 负责 12 月 22 日 ICL-VLA 单检查点交付的 C 角色。读当前目录 GOAL.md、INTERFACE.md、C/GOAL.md，运行 python3 plan.py C。立即完成双来源子任务标签和时间轴核验、有效前置状态及索引监督适配器，先发小样给 A。用同一候选分别验收自动定位、给序号执行、给名称执行、请求错误或前置条件缺失时的行为。不能用模拟器阶段控制策略。持续跟进到两种视频来源的定位与执行报告交付。
```

## D · 交互改善与同场景验收

```text
/goal 负责 12 月 22 日 ICL-VLA 单检查点交付的 D 角色。读当前目录 GOAL.md、INTERFACE.md、D/GOAL.md，运行 python3 plan.py D。先核对 E5.1 训练首败和补偿专家目标，发布历史数据适配器，补充同一策略的训练分区交互。用 A 冻结的唯一候选完成两类纯视频、预测阶段和同一首败的配对重试验收，比较保留、清空、打乱历史。禁止外接 E51-H、fit25 或 Plus 作为最终策略。跟进到复核、录像和离线交付。
```

## 本目录能直接检查什么

- `python3 plan.py all` 给出冻结评测分片与协议指纹，不会启动训练。
- `python3 test_contract.py -v` 测试交接、覆盖和计分。用带 JAX、Flax 的 Python 运行 `python -m unittest -v test_joint test_bridge test_nnx` 检查合成梯度、缓存分支和小型权重保存恢复。
- `joint_core.py`、`policy_bridge.py`、`runtime.py` 提供联合读出、动作流训练与采样函数、纯视频和历史输入处理。真实训练器、数据适配器、仿真评测和 release 由四台服务器按分工接入并运行。
- `handoff.py` 封存交换目录，`score.py` 核对候选哈希与评测结果。三种能力都需要真实证据，单纯通过软件测试不等于模型达标。
