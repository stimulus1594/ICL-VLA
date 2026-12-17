# ICL-VLA 第六轮 · 历史引导的动作校准

**已完成（2026-12-16）** · 四个独立的 8×H20 节点 · E51-H 第 9999 步 · LIBERO 仿真

四个角色的最终结果包、校验和、中文结论和合并统计见[第六轮结果归档](../fh_calibration_r6/README.md)。本轮未训练或更新策略；原始仿真轨迹、缓存、权重和本机审计信息不随公开归档分发。

[第五轮结果](https://github.com/stimulus1594/ICL-VLA/tree/f16c373e420ebc1f81d01df22ba7662ce47576b9/fh_mechanism_20261216) 中，±37° 的 132 个首败里，原策略重试成功 78 次，增强转向成功 111 次，显式几何校正成功 119 次。增强的每次规划平均花费约 245 ms，原策略约 123 ms。本轮验证这种收益在什么条件下成立、需要什么信息和多少计算。

| 节点 | 本机任务书 | 对照重点 | 正式首试数 | 每个首败重试数 |
|---|---|---|---:|---:|
| A | [角度与方向对照](A/GOAL.md) | ±18°、±28°、±42°、±52°，自适应幅度和只用正负号 | 720 | 6 |
| B | [目标任务迁移](B/GOAL.md) | 4 个留出任务和 4 个未做 L2 训练的熟悉任务，各有 0° 和 ±42° | 360 | 5 |
| C | [增益和动作延迟](C/GOAL.md) | 纯增益、纯延迟及叠加 ±42° 旋转 | 720 | 5 |
| D | [低开销校准](D/GOAL.md) | 低频更新、按需更新、单次前向与几何残差，复现 ±37° | 540 | 10 |

各机都从 `failure_history_calibration/` 目录开一个服务器 Codex 会话。角色按本地分配表指定。只复制该机对应的一条，不跨机启动。主流程不需要其他节点的运行结果。全部代码及共用 [GOAL.md](GOAL.md) 均应来自同一提交。

## A 机

```text
/goal 只执行第六轮 A。阅读当前目录 GOAL.md 和 A/GOAL.md，先跑 bash run.sh A plan。用本机 8 张 H20 验证四档旋转及固定方向对照。按 M0–M5 做预检、试跑、正式执行、跨卡复核、统计、中文图文结论和离线打包。监控到完成，保留负结果，不训练、不改旧实验、不等其他节点、不自动上传。
```

## B 机

```text
/goal 只执行第六轮 B。阅读当前目录 GOAL.md 和 B/GOAL.md，先跑 bash run.sh B plan。用本机 8 张 H20 核验真实任务划分，评测两组目标任务在无扰动和正负偏差下的迁移。按 M0–M5 完成试跑、正式执行、复核、中文分析和离线打包。监控到完成，保留低成功任务，不训练、不改旧实验、不等其他节点、不自动上传。
```

## C 机

```text
/goal 只执行第六轮 C。阅读当前目录 GOAL.md 和 C/GOAL.md，先跑 bash run.sh C plan。用本机 8 张 H20 核验 XY 增益和动作延迟的实际输入、队列清空及混合旋转，分开分析纯扰动和混合扰动。按 M0–M5 持续跟进预检、试跑、正式执行、统计、中文图文结论和离线打包。不训练、不改旧实验、不等其他节点、不自动上传。
```

## D 机

```text
/goal 只执行第六轮 D。阅读当前目录 GOAL.md 和 D/GOAL.md，先跑 bash run.sh D plan。用本机 8 张 H20 独立复现 ±37°，在 ±18°、±42° 比较动态刷新、低频刷新与单次前向校准的成功率和真实开销。按 M0–M5 监控至复核、中文图文报告和离线交付完成。不训练、不改旧实验、不等其他节点、不自动上传。
```

## 获取当前任务

本轮不需要下载此前的 LFS 结果包。已有干净的 main 可用 `git pull --ff-only origin main`。如果训练工作区有本地修改，在分发机用下面的 Bash 命令导出独立快照。将同一快照复制给四台服务器。无需在共享工作区反复切换版本。

```bash
set -eo pipefail
git fetch origin main
snapshot=$(git rev-parse FETCH_HEAD)
stage=$(mktemp -d)
git ls-tree -r --name-only "$snapshot" -- failure_history_calibration failure_history_mechanism failure_history_45/{experiment.py,h20.py,summary.py,server_env.sh} failure_history_switch/{protocol,worker,launch,analyze}.py |
while IFS= read -r file; do
  mkdir -p "$stage/$(dirname "$file")"
  git show "${snapshot}:$file" > "$stage/$file"
done
echo "$snapshot" > "$stage/SOURCE.txt"
cd "$stage/failure_history_calibration"
python3 ../failure_history_mechanism/check_inputs.py --code-only
echo "$PWD"
```

离线包解压后须保留四个同级目录。依赖原有 E51-H 权重、OpenPI、LIBERO、数据索引和分词器。运行、重试、校验和输出位置见 [总任务书](GOAL.md)。不要执行上一轮的 D/run.sh。

## 回收结果

四台各交付一份独立结果包。每包解压后应含 `report/metrics.json` 和 `report/primary.jsonl`。在本目录运行下式，路径分别指向四份 report 目录。

```bash
python3 statistics6.py /path/to/A/report /path/to/B/report /path/to/C/report /path/to/D/report > combined.json
```

合并器核验文件与样本覆盖，核对 A 和 D 的 360 条重叠首试与共同分支，再重新计算八个预设比较的 Holm 校正。检查 anchor37.mismatches，任何差异都应在解释新结果前说明。合并仅做配对和统计，不将复用初态当作额外独立证据。
