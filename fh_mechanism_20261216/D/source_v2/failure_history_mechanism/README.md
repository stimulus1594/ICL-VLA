# E51-H 失败历史研究 · 四台 8×H20 的任务分配

本轮是待执行任务，基于 [0bfcaf3 的实测记录](https://github.com/stimulus1594/ICL-VLA/tree/0bfcaf3d95090648459d0d23db93b3b77733a7e2/failure_history_switch)。先在同一个冻结模型上分别测量偏差能否被读出、能否改变动作、能否迁移到另一个任务。新增 D 机，用闭环干预检验模型的纠偏角度是否合适。四台机器各开一个服务器 Codex 会话，均从本目录启动，**每台只复制一条指令**。四台可同时开始，互不等待。

**已安排 A/B/C 的节点无需同步或重跑。** 本次只补充 D 目录及本页导航。A/B/C 沿用旧版协议、输出和五项主检验。D 请使用 [D/GOAL.md](D/GOAL.md) 和 D/run.sh，独立计分。

| 角色 | 主问题 | 正式工作量，不含预检和复核 | 交付 |
|---|---|---|---|
| [A 表征探针](A/GOAL.md) | 受控轨迹中的转角能从历史表示读出来吗？ | 300 个场景，2,340 个带符号的重放条件 | 跨任务留一探针、逐样本预测和泄漏检查 |
| [B 动作干预](B/GOAL.md) | 改变运动响应或历史命令时，下一次规划会按预测方向偏转吗？ | 90 个场景，540 个响应重放条件，另做命令和分层缓存对照 | 方向增益、层干预、假干预检查 |
| [C 闭环迁移](C/GOAL.md) | 同一偏差下，其他任务的真实失败能帮助重试吗？ | 历史库 420 次首试，目标 180 次首试，每个目标首败最多 9 次重试 | 分任务配对结果、历史来源、负迁移与晚切换 |
| [D 闭环纠偏角度](D/GOAL.md) | 同向增强或减弱，能否改善重试？ | 180 次正式首试，每个首败 8 次重试 | 重试成功率、同噪声对照、起步与后段干预 |

### A 机

```text
/goal 只执行当前目录 GOAL.md 和 A/GOAL.md 的 A 角色。先运行 python3 plan.py A，在本机独立目录实现、测试并运行冻结 E51-H 的分层角度探针。按 M0–M5 跟进到八卡结束、跨卡复核、逐场景结果、中文报告与离线交付。只训练离线探针，不更新策略，不等其他机器，不自动上传。
```

### B 机

```text
/goal 只执行当前目录 GOAL.md 和 B/GOAL.md 的 B 角色。先运行 python3 plan.py B，在本机独立目录实现、测试并运行固定命令回放、等效命令重标和分层 KV 干预。按 M0–M5 跟进到八卡结束、假干预与跨卡复核、逐场景结果、中文报告与离线交付。不更新策略，不等其他机器，不自动上传。
```

### C 机

```text
/goal 只执行当前目录 GOAL.md 和 C/GOAL.md 的 C 角色。先运行 python3 plan.py C，在本机独立目录实现、测试并运行双符号真实首败库及跨任务闭环重试。按 M0–M5 跟进到八卡结束、同前缀与跨卡复核、逐场景结果、中文报告与离线交付。不更新策略，不等其他机器，不自动上传。
```

### D 机

```text
/goal 只执行当前目录 D/GOAL.md。使用本机 8 张 H20，依次完成 D 机预检、试跑、正式评测、跨卡核对、统计与中文报告。先运行 bash D/run.sh plan。冻结 E51-H 9999，在 ±37° 下检验增强或减弱历史引起的方向偏转能否改善重试。按 M0–M5 跟进至离线交付，保留负结果，不等其他机器，不训练，不自动上传。
```

### 分发与汇总

已同步整个项目时，进入 `failure_history_mechanism/`。旧项目有本地改动时，可从另一个目录导出任务快照。在已有仓库根目录执行下面的命令，每台的临时目录不同，原工作区不切分支。

```bash
set -eo pipefail
git fetch origin main
snapshot=$(git rev-parse FETCH_HEAD)
stage=$(mktemp -d)
git ls-tree -r --name-only "$snapshot" -- failure_history_mechanism failure_history_45/{experiment.py,h20.py,summary.py,server_env.sh} failure_history_switch/{protocol,worker,launch,analyze}.py | while IFS= read -r f; do
    mkdir -p "$stage/$(dirname "$f")"
    git show "${snapshot}:$f" > "$stage/$f"
done
cd "$stage/failure_history_mechanism"
printf '%s\n' "$snapshot" "$PWD"
python3 plan.py all
python3 check_inputs.py --code-only
```

离线包解压后同样进入 `failure_history_mechanism/`。包内附带八个旧版参考文件，机器上仍需原有 E51-H 权重、OpenPI、LIBERO 和数据环境。A/B/C 核对同一份协议指纹。D 额外核对自己的版本指纹。

[A/B/C 总任务书](GOAL.md) 说明原三机协议、输入、交付格式和统计规则。附带分片、输入校验、配对重放、缓存干预及复核代码。**A/B/C 各角色的 GPU 驱动、特征读出和报告由服务器 Codex 按各自任务书实现**。`plan.py` 只生成计划，无 GPU 副作用。旧轮次的启动脚本不会运行这轮实验。

D 机在本机直接使用 `bash D/run.sh score`，无需把 D 的交付传给 review.py。A/B/C 三台结果都取回后，在分发机运行。三个参数是各机交付包解压后含 `meta.json` 的目录。

```bash
python3 review.py /path/to/A /path/to/B /path/to/C > combined.json
```

不要求三台共享写入目录。仅在校验无异常、`complete_family=true` 且人工核对交付原始表后，才用五项 Holm 校正结果作联合判断。单机结果可先独立解读，禁止把重复场景或跨卡副本计为额外样本。
