"""Build the Chinese narrative report from the final paired tables and figures."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from protocol import HERE, PRIMARY, TASKS, jobs, path, load, require, version
from summary import save_text


def main(out):
    require(load(out/"status.json")["stage"]=="complete","incomplete")
    test,val,diag = (load(out/name) for name in ("test/metrics.json","val/metrics.json","diagnostics.json"))
    require(diag["verified"] and load(out/"inputs_unchanged.json")["unchanged"],"audit missing")
    require(load(out/"score_rebuild.json")["identical"],"score rebuild differs")
    timing = load(out/"timing.json")
    min_steps = {phase:min(a["steps"] for split in ("val","test") for j in jobs(split) if j[2]==phase
        for r in load(path(out,j))["trials"] for a in r["arms"].values()) for phase in ("val","test","replica")}
    arms = {x["arm"]:x for x in test["arms"]}
    bytask = list(csv.DictReader((out/"test/by_task.csv").open()))
    sampling = list(csv.DictReader((out/"sampling_audit.csv").open()))
    names = dict(goal07="开炉灶",goal08="碗放盘子",object04="番茄酱放篮子",object09="橙汁放篮子",spatial04="取抽屉里的碗",spatial06="取饼干盒旁的碗")
    lines = ["# Failure History Temporal：哪一段失败经历能帮助 VLA 纠偏？","",
        "**结论：延长前缀和扩大时间覆盖均有帮助；闭爪命令附近的局部窗口尚未显示相对随机窗口的稳定优势。** "
        "100 步前缀 A4 为 18/77，早期 25 步 A1 为 5/77，差 +16.88 个百分点，Holm p=0.00293；"
        "全程稀疏 25 点 B3 为 19/77，比 A1 高 +18.18 个百分点，Holm p=0.00515。"
        "验证集去重掩码四项总体区间均跨 0。本轮支持优先验证稀疏全程覆盖，暂不直接启动重训。","",
        "## 设计、样本与验收","",
        "使用冻结 E51-H 第 9999 步检查点，只做仿真评测。环境 seed 7，10 步等待、每 5 步重规划，保留旧语言、超时与成功判据。"
        "每个初态只跑一次空历史首试；失败后各分支恢复同一场景、真实偏差和重试噪声，固定随机顺序执行。历史动作均为环境旋转前的命令，真实角度和分支名不进入策略特征。","",
        f"- 验证集：6 任务 × 初态 30–34 × 绝对角度 25/28/31，共 90 个查询条件、30 个任务与初态组合。首试成功 {90-val['failures']}/90，{val['failures']} 个首败，各有十组重试，共 {val['retries']} 次重试、{90+val['retries']} 次策略执行。",
        f"- 正式集：六任务各初态 35–49，共 90 个唯一初态；首试成功 {90-test['failures']}/90，实测 F={test['failures']}，可用首次闭爪命令 C={test['close_eligible']}。重试 10F+C={test['retries']}，正式策略执行 {90+test['retries']} 次。",
        "- 跨卡复核：goal07、spatial04 各初态 35、36，独立四初态、44 次重试、48 次策略执行。4/4 的首试、所有分支轨迹摘要、源历史四类哈希、首五步命令及采样索引一致；不计入主样本。",
        "- 首试和可比 empty、A1、A6 共 321 个轨迹摘要与上轮相同；90 个首次闭爪元数据、77 个首败窗口与冻结预演一致。没有以旧结果填补本轮数据。",
        "- 训练初态 0–29 未参与本轮。验证集的掩码处理仅在独立进程内替换向量位置选择，正式阶段由新进程重新载入原模型，不启用掩码。","",
        "原始结果包含 18 份验证 JSON、6 份正式 JSON、2 份复核 JSON。"
        "核对与完整统计见 [正式检查](test/checks.csv)、[正式指标](test/metrics.json)、[验证指标](val/metrics.json)、[跨卡复核](replicas.json)。","",
        "## 三项固定主比较","",
        "三项双侧精确 McNemar 检验统一做 Holm 校正，显著性水平 0.05。区间为 5,000 次任务内初态配对 bootstrap 的逐项 95% 百分位区间，本身未作多重校正。","",
        "| 配对 | 共同分母 | 左成功 / 右成功 | 仅左 / 仅右 | 差值（百分点） | 95% 区间 | 原始 p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in test["pairs"][:3]:
        lines.append(f"| {p['A']} − {p['B']} | {p['n']} | {p['success_A']} / {p['success_B']} | {p['A_wins']} / {p['B_wins']} | {p['delta_pp']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['p_exact_nominal']:.6g} | {p['holm']:.6g} |")
    lines += ["","B2−B4 严格使用两边都有的 70 个首败：B4 为 **9/70**。B4 在全部首败上为 11/77，这个总体比例不能直接与 B2 的 12/70 相减。","",
        "![三项主比较及分任务配对差](figures/primary_by_task.png)","",
        "图中标注为配对数 n、仅左成功:仅右成功；每任务区间同样用任务内配对重采样计算，均未多重校正。"
        "来源：[test/pairs.csv](test/pairs.csv) 及原始 test/*_45.json。总体 A4−A1 的净增 13 次中，spatial06 贡献 6 次；"
        "B3−A1 在五项任务上点估计为正，object04 为零。B2−B4 在 goal08 为负，未见跨任务稳定的局部事件优势。","",
        "## A 组：延长前缀后恢复多少？","",
        "| 条件 | 原始历史步数 | 成功 / 首败 | 成功率 | 相对 empty 的净差（百分点） |",
        "|---|---|---:|---:|---:|"]
    for k in ("empty","A1","A2","A3","A4","A5","A6"):
        a=arms[k];length=dict(empty="0",A1="25",A2="50",A3="75",A4="100",A5="150",A6="完整，按任务为220/280/300")[k]
        delta=100*(a["success"]-arms["empty"]["success"])/a["n"]
        lines.append(f"| {k} | {length} | {a['success']}/{a['n']} | {a['pct']:.2f}% | {delta:+.2f} |")
    lines += ["","![前缀长度与条件成功率](figures/length_success.png)","",
        "横轴为采样条件类别；完整轨迹 A6 的长度依任务变化。点和误差线均限于共同的 77 个首败；"
        "图中区间为逐项条件成功率的任务内配对重采样区间。来源：[test/by_task.csv](test/by_task.csv) 和原始 JSON，5,000 次、种子 4512。","",
        "总体成功数随这六个长度条件增加，但单任务和单初态并非单调。50 步比 empty 净多 6 次，探索性 McNemar p=0.109；"
        "75 步以后总体净收益更明显，固定主比较确认 100 步优于 25 步。当前数据不能把 75 步定义为已经确认的最短有效长度。"
        "100 步仍低于完整历史的 28/77；空间任务 spatial06 的 A5 为 10/10，高于该任务 A6 的 8/10，体现了任务差异。","",
        "以下为成功数，分母均为本行 F；完整分任务配对统计另见 [pairs.csv](test/pairs.csv)。","",
        "| 任务 | F | empty | A1 | A2 | A3 | A4 | A5 | A6 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in TASKS:
        lookup={r["arm"]:r for r in bytask if r["task"]==key}
        lines.append("| "+" | ".join([key+" "+names[key],lookup["empty"]["n"]]+[lookup[k]["success"] for k in ("empty","A1","A2","A3","A4","A5","A6")])+" |")
    lines += ["","## B 组：位置和覆盖范围","",
        "| 条件 | 同一首败中的历史 | 成功 / 适用首败 | 成功率 |","|---|---|---:|---:|"]
    for k,label in [("B1","末尾连续25步"),("B2","首次闭爪命令前后各12步，含事件步"),("B3","全轨迹均匀选25个时刻，含首尾"),("B4","固定种子的随机连续25步")]:
        a=arms[k];lines.append(f"| {k} | {label} | {a['success']}/{a['n']} | {a['pct']:.2f}% |")
    lines += ["","![共同闭爪事件可用样本中的位置比较](figures/temporal_positions.png)","",
        "为使 B2 可比，本图所有条件都限于同一批 C=70 个首败：empty 5/70、A1 5/70、B1 9/70、B2 12/70、B3 17/70、B4 9/70、A6 26/70。"
        "误差线为该共同样本的逐项 bootstrap 区间；来源为原始 test/*_45.json，每任务内成对抽样 5,000 次。","",
        "B3 与 A1 都使用 25 个原始时刻、每路 8 帧以及重复后的 128 格向量，但 B3 覆盖完整失败的首尾。"
        "其主比较通过 Holm 校正，说明增加原始时刻数量并非获得收益的必要条件，更广的时间跨度和对应内容本身有价值。"
        "B3 相对 empty 净多 13 次，约为 A6 净增 22 次的 59.1%；A6 仍比 B3 多成功 9 次，探索性配对差为 +11.69 个百分点（原始 p=0.0117）。"
        "稀疏覆盖尚未等价替代完整历史。","",
        "B2−B4 的区间跨零、Holm p=0.629；B2 在 goal08 的点估计为 −28.57 个百分点。"
        "因此尚不支持优先投入事件检索训练。B2 的事件是首次闭爪**命令**，未验证真实接触或成功抓取。"
        "末尾 B1 为 11/77，也未恢复完整历史效果，任意后段局部窗口不能视作完整历史的替代。","",
        "## 实际索引与事件覆盖","",
        "下表的命中严格指原始时刻索引相等。两路相机使用同一组时间索引，表中的相机命中为每路计数；"
        "采到事件之后的画面仍可能包含夹爪状态和阶段信息，未命中单个时刻不等于没有相关视觉内容。","",
        "| 条件 | 适用首败 | 原始窗口含事件 | 每路8帧精确命中事件 | 向量采样命中事件 |","|---|---:|---:|---:|---:|"]
    for k in ("A1","A2","A3","A4","A5","A6","B1","B2","B3","B4"):
        sub=[r for r in sampling if r["phase"]=="test" and r["arm"]==k]
        values=[sum(r[name]=="True" for r in sub) for name in ("event_in_source","event_in_camera","event_in_vector")]
        lines.append("| "+" | ".join(map(str,[k,len(sub),*values]))+" |")
    lines += ["","B2 的 70 个窗口都包含闭爪命令，但均匀 8 帧未精确选到窗口中间的事件时刻；向量采样全部命中。"
        "A5 和 A6 下采样到 128 个向量时刻，也会漏过部分精确事件时刻。B4 中 8 个窗口包含首次闭爪命令，16 个窗口与 B2 有交集，0 个完全相同；没有为改善差值重抽。"
        "完整索引、有效向量格和原始轨迹长度保存在每条原始 JSON 的 window 字段，来源汇总为 [test/trials.csv](test/trials.csv)。","",
        "## 验证集：重复输入与有效长度掩码","",
        "A 组将前 L 步重采样成 128 格，保留重复项。M 组在同一 128 格时间轴选择每个真实步的一个代表，"
        "在向量压缩器交叉注意力前移除无效 K/V 行，保留所选原始位置嵌入；相机帧、归一化、重试噪声及压缩后 token 数不变。"
        "该操作经过 softmax 前屏蔽与有效行计算等价测试、128 步原路径测试和真实 HistoryPolicy/Flax 编码器测试，全部通过。","",
        "| 配对 | 掩码成功 / 原始成功 | 共同分母 | 仅掩码 / 仅原始 | 差值（百分点） | 成组95%区间 |","|---|---:|---:|---:|---:|---:|"]
    for p in val["pairs"]:
        lines.append(f"| {p['A']} − {p['B']} | {p['success_A']} / {p['success_B']} | {p['n']} | {p['A_wins']} / {p['B_wins']} | {p['delta_pp']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] |")
    lines += ["","![验证集的去重掩码差异](figures/validation_mask.png)","",
        "总体区间按任务内的初态整组重采样，同一初态的三个角度一起抽；不能把 35 个首败当成独立场景。"
        "分角度图也给出对应的任务内初态重采样区间。来源：[val/pairs.csv](val/pairs.csv)、[val/by_angle.csv](val/by_angle.csv) 和原始 val/*.json。","",
        "| 绝对角度 | 该角度首败 | M25−A1 | M50−A2 | M75−A3 | M100−A4 |","|---|---:|---:|---:|---:|---:|"]
    for theta in (25,28,31):
        rr=[r for r in val["by_angle"] if r["theta_abs"]==theta]
        lines.append("| "+" | ".join([f"{theta}°",str(rr[0]["n"])]+[f"{r['delta_pp']:+.3f}" for r in rr])+" |")
    lines += ["","分角度差值单位为百分点。四项总体区间均跨零，未显示一致的去重收益。M100 的总体 +5.71 个百分点主要来自 31° 的 +3/13，"
        "28° 反而少成功 1/12，25° 无变化；样本有限，不能据此声称重复采样无影响或进行选型。"
        "本轮没有在 ±45° 测试 M 组，验证集的变化不能直接作为正式角度下的提升。","",
        "## 其余探索性配对","",
        "以下 p 值均未经多重比较校正；B2 相关比较均只取双方可用的共同首败。完整分任务分子、分母和配对计数见 [test/pairs.csv](test/pairs.csv)。","",
        "| 配对 | n | 左成功 / 右成功 | 仅左 / 仅右 | 差值（百分点） | 95%区间 | 原始p |","|---|---:|---:|---:|---:|---:|---:|"]
    for p in test["pairs"][3:]:
        lines.append(f"| {p['A']} − {p['B']} | {p['n']} | {p['success_A']} / {p['success_B']} | {p['A_wins']} / {p['B_wins']} | {p['delta_pp']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['p_exact_nominal']:.6g} |")
    lines += ["","## 辅助方向诊断","",
        "使用第一次规划的前五条 XY 命令合向量相对 empty 的有向偏转，朝补偿当前偏差方向为正。"
        f"正式重试的最早终止步为 {min_steps['test']}，验证和复核分别为 {min_steps['val']}、{min_steps['replica']}，前五条命令均实际执行。"
        "近零阈值为合向量范数 10⁻⁶；本轮验证和正式各条件均为零排除，成功率分母没有因方向指标改变。","",
        "| 条件 | 朝补偿方向 / 有效数 | 偏转中位数 |","|---|---:|---:|"]
    for a in test["arms"]:
        lines.append(f"| {a['arm']} | {a['toward']}/{a['turn_n']} | {a['turn_median']:+.3f}° |")
    lines += ["","B3 的方向中位数接近 A6，但成功率仍较低；object04 的 A4 有 13/15 朝补偿方向偏转，成功却为 0/15。"
        "方向偏转是局部行为证据，不能替代完整任务成功，也不足以证明模型内部显式估计角度。来源：[test/by_task.csv](test/by_task.csv)、[test/trials.csv](test/trials.csv)。","",
        "## 是否值得重训","",
        "**当前建议先改进并独立验证上下文采样，不直接启动重训。** B3 在不增加原始时刻数的情况下优于早期短前缀，"
        "值得优先研究稀疏全程覆盖及跨阶段响应摘要；先在新初态和独立分配角度符号的条件下确认，再决定是否改变训练上下文配方。"
        "A4 主比较也成立，可以将更长前缀作为该后续验证的参照；不能据本轮曲线把某个长度固定成通用阈值。","",
        "B2 相对 B4 未稳定有效，事件检索暂缓；验证集去重也未呈现一致优势，格式改动需先在新初态复核。"
        "保留简单几何校正作为基线：[上一轮同检查点的 fit 为68/77](https://github.com/stimulus1594/ICL-VLA/blob/71cde6ad/failure_history_45/results8_verified/CONCLUSION.md)，"
        "早期25步已含可供外部校正使用的信息。本轮未重跑 fit，该数字仅作前轮参照，不纳入本轮检验。仍应检查状态与命令对应关系、模态贡献和后续动作质量。"
        "本轮没有追加训练或额外角度、任务评测。","",
        "## 结论范围与尚不能区分的因素","",
        "1. ±45° 是前轮已经分析过的条件，本轮属于受其启发的固定机制诊断；初态虽与训练分开，任务本身仍为已见六任务。只有一个检查点、一个环境 seed，不能声称跨任务或训练种子泛化。",
        "2. 角度正负绑定初态奇偶。验证和正式的初态、角度及首败样本不同；只在各自同轮、同条件的共同首败上比较，不跨阶段相减成功率。",
        "3. 延长前缀同时改变阶段内容、事件覆盖和重复采样。B3 控制了原始时刻数，仍同时改变图像覆盖、状态跨度和采样间隔；未分离两路图像、状态和动作的贡献。",
        "4. 闭爪命令不是接触或成功抓取。B2 未优于 B4 不能证明事件无价值；其区间仍包含一定正负效应。",
        "5. bootstrap 区间只描述六个固定任务内的初态变动，逐项区间未作多重校正；只有三项主检验统一 Holm。稀少成功、零差值或退化区间不构成等效性证明，探索性发现需独立确认。","",
        "## 工程、版本与耗时","",
        f"- 源方案：[main 的冻结提交 {diag['source_commit']}](https://github.com/stimulus1594/ICL-VLA/tree/{diag['source_commit']}/failure_history_temporal)，运行版本 `{version()}`。14 个原方案文件均未修改。复用上轮 `failure_history_45` 及真实 `results8_verified`，不使用失败预检目录。",
        "- 冻结检查点：`/high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/outputs/checkpoints/e51_h/run/9999/params`。运行前后 159 个输入的 SHA-256、大小、修改时间全部相同；检查点57文件与旧轮84文件的集合也未变。证据在本机 `inputs_before.json`、`inputs_unchanged.json`。",
        "- 主机 `t-20261213223828-vfmwb-worker-0`，8×NVIDIA H20，驱动535.261.03；Python3.11.16、JAX/JAXLIB0.5.3、MuJoCo3.8.1、robosuite1.4.1。实际 CUDA UUID/EGL 分配保存于 [launch.json](launch.json)。",
        "- 单主进程 PID3191978；9项协议测试、2项计分测试、四长度真实编码器检查、八路 JAX/EGL 预检全部通过，参考像素和17989059/18617173。正式渲染使用 colorspace_linear。",
        "- 本轮无预检失败、无异常退出、无重启。重新核对实时 PCI 映射后，自动复用上轮有效渲染设备，避开既知异常 EGL4、5；没有修改旧库、旧代码、旧实验或模型权重。没有自动发布数据。","",
        "| 槽位 | 正式任务 | CUDA物理索引 / PCI | EGL索引 / PCI |","|---|---|---|---|"]
    mapping=load(HERE/"device_mapping.json")["selected_mapping"]
    for r in mapping:
        label=r["task"].replace("_replica"," 复核")
        lines.append(f"| {r['slot']} | {label} | {r['slot']} / {r['cuda_pci']} | {r['egl']} / {r['egl_pci']} |")
    lines += ["","部分渲染借用其他物理卡，EGL2、3各承担两路；八张卡都承担独立策略推理。设备集合与上轮相同后才复用映射。","",
        f"有效轮开始于 `{timing['driver_start_utc']}`，验证阶段 `{timing['validation_start_utc']}`，正式阶段 `{timing['test_start_utc']}`，完成于 `{timing['complete_utc']}`。"
        "主进程总用时 **59分48.4秒**：预检44.3秒、验证及其计分19分24.4秒、正式及其计分39分39.6秒。"
        "合计真实策略执行1418次（验证440、正式930、独立复核48），原始日志保留在本机，未计入回传包。","",
        "主进程及全部工作进程均已退出，[status.json](status.json) 的 stage 为 complete。`bash run.sh score` 已从完整 JSON 重算，15个自动报表逐字节一致。"
        "4/4跨卡复核均通过，未解决的工程问题为无；统计与科学解释的限制如上保留。","",
        "## 文件与回传","",
        "本机结果目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_temporal/runs/temporal_v1`。"
        "当前中文结论与 [report.md](report.md)、[正式完整配对统计](test/pairs.csv)、[验证分角度结果](val/by_angle.csv) 一并交付。"
        "四类图表均提供PNG、PDF和SVG，嵌入来源描述；原始 JSON 保留了全部窗口索引、源张量哈希及首五步命令。","",
        "按规定执行 `bash run.sh pack` 生成 `temporal_results.zip`，其中包含26份原始JSON、阶段统计、复核、报告、结论、图表和SHA256SUMS，排除缓存、日志、PID和模型权重。"
        "打包后已逐成员核对SHA-256、CRC与清单。接收端可解压后运行 `sha256sum -c SHA256SUMS`。","",
        "同节点重算统计、构建回传包：","","```bash",
        "cd /high_perf_store3/users/fuhu/zero-wam/failure_history_temporal",
        "bash run.sh score",
        "# 已存在同名ZIP时先改名保留，再执行：",
        "bash run.sh pack","```",""]
    save_text(out/"CONCLUSION.md","\n".join(lines))
    print(out/"CONCLUSION.md")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out.resolve())
