# 总任务书 · 失败轨迹中的旋转信息能否指导重试

版本 fh-mechanism-20261216-v1　｜　2026-12-16　｜　单机独立执行，三机离线合并

## 研究问题与边界

在旧版的 77 个共同首败上，前 25 步同向重放与反向重放的第二次成功数为 [5 与 3](https://github.com/stimulus1594/ICL-VLA/blob/0bfcaf3d95090648459d0d23db93b3b77733a7e2/failure_history_45/results8_verified/CONCLUSION.md)，显式校正为 68。重试前 25 步一致后，保留完整历史比换成稀疏历史[多成功 8 次](https://github.com/stimulus1594/ICL-VLA/blob/0bfcaf3d95090648459d0d23db93b3b77733a7e2/failure_history_switch/runs/switch_v1/CONCLUSION.md)。这些数字用于解释研究动机，不用于新样本计数或筛选。

- **A** 找到能在留出任务上读出偏差的表征。只有探针读得出，不能推出动作专家采用了这一信息。
- **B** 固定当前输入和噪声，分别改变历史中的响应和命令，并检验缓存替换的影响。干预可能带来分布变化，不能凭一处最大效应认定模型计算了物理方程。
- **C** 从另一项任务取真实失败，区分同向帮助与反向干扰，并检验后段切换。测试中用角度标签选择历史只是一种诊断，上线时没有这种选择器。

六项均为 E51-H 已见任务。主偏差为本轮新设的 ±37°，大于 E51-H 训练的 25°、28°、31°，属于同一平面旋转族。初态 35–49 已用于旧轮次，不能宣称全新独立场景。A、B 为受控合成诊断，C 为实际仿真首败，两种分母分开。三台同一检查点，无法据此断言跨模型、跨训练种子或真机泛化。

## M0　领取、预检和独立工作区

1. 读本文件和对应的 [A](A/GOAL.md)、[B](B/GOAL.md) 或 [C](C/GOAL.md)。只执行自己的一份。机器分配由操作者在本地维护。不得跨节点登录、修改其他项目或接管其他运行。检查主机、分配、显存、占用进程、磁盘和环境。若与旧任务争卡，先做 CPU 工作，保留旧任务并报告实际冲突。
2. 从本目录运行下方 Bash 命令。先执行本机对应的 `export ROLE=A`、`export ROLE=B` 或 `export ROLE=C`。若工作区迁移，覆盖 FH_ZW、FH_SHARED、FH_ENV、FH_TOKENIZER 或 FHM_HOME。代码、缓存、日志、分析和进度只写自己的 ROOT。不同协议版本另建新目录，避免在三台共享的 git 工作区并发改源码。

```bash
set -eo pipefail
: "${ROLE:?先设置本机角色，例如 export ROLE=B}"
case "$ROLE" in A|B|C) ;; *) exit 2 ;; esac
export SRC="$(pwd -P)" FH_ZW="${FH_ZW:-/high_perf_store3/users/fuhu/zero-wam}"
export ROOT="${FHM_HOME:-$FH_ZW/fh_mechanism_20261216}/$ROLE"
export FH_PREV="$SRC/../failure_history_45"
mkdir -p "$ROOT"/{code,logs,audit,outputs,delivery}
out="$ROOT"
source "$FH_PREV/server_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.18
python "$SRC/plan.py" "$ROLE"
python "$SRC/plan.py" "$ROLE" --jsonl > "$ROOT/audit/plan.jsonl"
python "$SRC/check_inputs.py" --ll "$LL_ROOT" --cf "$CF_ROOT" --tokenizer "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
python "$SRC/test_contract.py" -v
python "$SRC/test_replay.py"
```

3. 冻结 `$LL_ROOT/outputs/checkpoints/e51_h/run/9999/params`。从 [inputs.json](inputs.json) 校验 23 个参数文件、7 个 E5.1 源文件、8 个参考文件、3 个 CF 数据文件和分词器。保留输入校验日志，结束后再次核对。若取错环境、源码或权重，先切回正确只读版本。不得下载替代模型、修改共享环境或用另一轮结果补数。
4. 输出 `PROGRESS.md`，附 UTC、当前角色、代码来源、库版本、输入指纹、进程、显卡映射和运行命令。正式试验前生成本机代码快照与 SHA256，保留原分片和预设统计。单机脚本路径由本机自行组织，禁止修改已分发的协议文件。

## M1　实现本机驱动并验收输入

- 可复用 [experiment.py](../failure_history_45/experiment.py) 的 preflight、模型启动和几何基线，[h20.py](../failure_history_45/h20.py) 的锁与八卡渲染检查，以及 [worker.py](../failure_history_switch/worker.py) 的上下文缓存和恢复逻辑。参考文件为只读。将 `$SRC`、`$FH_PREV` 加到自己的模块路径，保留 server_env.sh 的 PYTHONPATH。若导入旧 switch，避免同名 protocol、worker、analyze 污染。
- 每台一个调度进程，八个槽位，每进程一张可见 CUDA 卡，独立确定 EGL 映射。先查 UUID、PCI 和占用，八路执行未打补丁的 render_check；旧参考双相机像素和 17989059、18617173。正式在独立进程使用 colorspace_linear。若不同，排查驱动和实际渲染设备，不能把黑屏算失败。不要跨主机抄上次 UUID 或 EGL 编号。
- 使用 `e51_h`、`demo=history`、环境 seed 7、原语言和超时，10 步等待，每次规划执行 5 步。读取两路各 8 图、128 格状态、128 格旋转前命令，经过原始归一化。只有 C 的 fit25 可在模型输出外校正动作。真值、符号、文件名、初态编号、分支名、是否成功及其他任务文本绝不作为策略输入。
- 以 [plan.py](plan.py) 的 `cells(ROLE)` 为唯一分片依据。所有符号在同一初态内配对，`seeds()` 分别固定 NumPy reset、空历史生成和策略查询。环境构造后、每次 reset 前恢复对应 reset 种子和家具初始化器列表长度。每个初态构造独立环境，结束关闭，模型可在同卡复用。正负号都用实际角度，原始 `latent.scene_theta` 按奇偶翻号，调用前令 `theta_abs = theta if i%2==0 else -theta`，再核对运行时实际值。A/B 直接调用 [stimulus.py](stimulus.py)，该脚本在等待结束后显式设带符号角。
- 同一主实验之前在验证初态 30、31 上做工程试跑，检查真值未泄漏、reset 一致、动作及掩码、显存和可恢复性。工程试跑单列，不能选取正式指标。记录吞吐、剩余工时和磁盘估算。调度器需有互斥锁、每卡日志、原子分片写入、断点校验和状态查询。遇到单卡故障只重跑该分片，重新绑定时记录设备变化并复核锚点。不得杀其他任务。

## M2–M3　按分任务书实施

A、B、C 没有跨机前置依赖。A 与 B 必须调用相同的中性命令生成和回放函数，不能从另一台拷贝预测。C 在自己节点先完成历史库。按每条分片的 replica 字段独立复跑 goal07、spatial04 的初态 35、36，共四场景。副本分配在主槽位偏移 4 的物理卡，核实 UUID 不同。复核输入、方向、预测、轨迹、动作和成功标签，公开任何数值漂移。副本、试跑和重放都不计入正式首败数。

## M4　统一统计及复核

主分析锁定五个双侧比较。正方向是预期方向。A 的符号准确率相对 50%，B 的 R、U 两种方向增益相对 0，C 的跨任务同向相对反向、相对空历史。其他层、角度、窗口、任务及切换对照均为辅助分析。单机先报原始值，合并后统一 Holm 校正，家族显著性水平 0.05。不得替换不显著的主结果。

- 以任务内初态为块，正负条件一起保留。按任务分层、初态配对重采样 5,000 次，给出逐项 95% 区间，区间未作多重校正。符号翻转检验对同一初态的全部差值同时翻号，50,000 次，种子 3716。检验依赖块间独立与零假设下的符号可交换性。C 以符合条件的首败次数为分母，仅在固定借用库条件下推断。A 的推断以冻结的探针为条件。
- 单机交付目录中 `meta.json` 至少含 `role`、`protocol`（plan.fingerprint()）、`checkpoint_sha256`（check_inputs.py 输出）、本机代码哈希、实验环境、开始与结束时间。附 `primary.jsonl` 和分任务书规定的逐条证据，JSON 中保留原始精度，禁用 NaN。只在主表写正式样本。运行 `python "$SRC/review.py" "$ROOT/delivery" > "$ROOT/audit/review.json"`，另从原始记录独立复算。A/B 都交付时按 u0、r_minus、r_plus、query 四个哈希逐条核验。缺失、重复、错误供体、混用模型必须处理，不能覆盖原始记录。
- review.py 仅是主要数值与格式核验，不能替代原始执行证据和工程检查。缺失场景、提前终止、渲染错误、对照不一致时保留全部日志，修复可复现问题；无法补全时交付明确标为 incomplete 的报告和缺口，不填零、不换样本、不宣称完成。

### 合并后如何判断

| 观察结果 | 可支持的判断 | 还要排除什么 |
|---|---|---|
| A 能读方向，B 两种干预都弱 | 在当前读出下表征可分，方向增益证据不足 | 先看区间和幅度，再做直接沿解码方向的增删干预 |
| B 只在改变命令时有响应 | 历史命令影响动作 | 排查复制命令或输出方向先验 |
| A、B 都有信号，C 未见匹配收益 | 简短受控轨迹和自然失败历史之间的迁移仍待验证 | 比较任务、历史长度、供体差异及幅度，不定位为单一内部瓶颈 |
| C 同向优于反向，未优于空历史 | 对方向敏感，可能只是反向干扰 | 不能据此声称跨任务适应提升 |
| C 两个比较均有明确正收益 | 在本轮已见任务及固定供体库中，匹配偏差的借入历史有用 | 用与实验设计无关的新任务、另一种偏差和其他模型复核 |

报告效应大小和区间，不能把不显著直接当作不存在、等效或相反方向显著。三份结果均须保留，包括不支持假设的情况。此轮无策略训练任务。

## M5　交付

每台交付一份独立目录和校验包。包含 `meta.json`、`primary.jsonl`、角色明细、逐任务表、复核明细、运行命令与可复现的新增代码、主要日志、`PROGRESS.md`、`CONCLUSION.md`、带单位和分母的图和 `SHA256SUMS`。大特征与原始图像可保留于本机，附哈希及重建指令。包中禁止夹带权重、凭据、宿主机标识、私有路径或完整环境变量，原始机器信息留在本机 audit。产物在本机输出为 A_results.zip、B_results.zip 或 C_results.zip，并给出 SHA256。先验证解压重算。不要自行推送、合并别机结果或替别人发布任务。
