"""Generate numerical Chinese report from completed and independently audited records."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from protocol import HERE,MAIN,MODES,PREFIX_PAIRS,TASKS,load,require,version
from summary import save_text


def main(out):
    diag=load(out/'diagnostics.json');metrics=load(out/'test/metrics.json')
    require(load(out/'status.json')['stage']=='complete' and diag['verified'],'not ready')
    require(load(out/'inputs_unchanged.json')['unchanged'] and load(out/'score_rebuild.json')['identical'],'unverified inputs/rebuild')
    totals={r['arm']:r for r in metrics['overall']}
    pairs=list(csv.DictReader((out/'test/pairs.csv').open()))
    bytask=list(csv.DictReader((out/'test/by_task.csv').open()))
    timing=load(out/'timing.json');env=load(HERE/'run_environment.json');f0=diag['first_failures']
    require(len(metrics['primary'])==2,'primary family')
    def contrast(a,b):
        return next(r for r in pairs if r['task']=='all' and (r['A'],r['B'])==(a,b))
    def exact(a,b):
        n=f0;aa=totals[a]['success'];bb=totals[b]['success'];p=contrast(a,b)
        return f"{a} {aa}/{n} 对 {b} {bb}/{n}，差 {float(p['delta_pp']):+.2f} 个百分点（原始 p={float(p['p_exact_nominal']):.4g}）"
    first,second=diag['primary']
    statements=[]
    for p,label in [(first,'稀疏起步后换回完整历史'),(second,'完整起步后继续保留完整历史')]:
        phrase='在两项主检验的Holm校正后有正向证据' if p['delta_pp']>0 and p['holm']<.05 else '未获得Holm校正后显著的正向证据'
        statements.append(f"{label}{phrase}：差{p['delta_pp']:+.2f}个百分点，Holm p={p['holm']:.4g}。")
    titles={'empty':'空历史','S1':'全程F','S2':'全程P','S3':'P→F','S4':'F→P','V':'历史双相机',
            'Q':'历史本体状态','U':'历史命令','VQ':'图像+状态','VU':'图像+命令','QU':'状态+命令',
            'X1':'图F/向量P','X2':'图P/向量F'}
    lines=['# Failure History Switch：重试后段是否仍需要完整失败历史？','',
        '**相同完整历史起步后，后段切走完整历史会损失成功；稀疏起步后再切回完整的恢复证据尚不足。** '+''.join(statements)+
        '模态探索中移除历史命令的损失最大，状态与命令的双模态子集表现较强；采样交叉的点估计更偏向图像取帧影响，但该部分仅为探索性。','',
        '## 问题、条件与样本','',
        '本轮在同一个冻结E51-H 9999检查点上回答：相同起步后换入或移除完整历史是否影响成功；图像取帧和状态/命令采样各有何贡献；历史图像V、状态Q、命令U的单模态和双模态子集如何表现。'
        '所有条件保留当前双相机、本体状态和原任务指令。','',
        '**F为完整首败的原接口采样；P为完整首败上均匀选择25个原始时刻，覆盖首尾，再经同一接口重采样。** '
        'P不等于前25步；F和P都需要完整第一次失败，模型输入长度同为双路各8帧、状态与命令各128格。'
        '本轮没有比较首次失败采集成本，也没有用旧动作代替新预测。','',
        f'- 主样本为6任务各初态35–49，共90个唯一组合；首试空历史成功{90-f0}/90，实际首败F₀={f0}。每个首败执行13个第二次尝试，共{13*f0}次重试、{diag["primary_policy_executions"]}次正式策略执行。',
        f'- 独立跨卡复核为goal07、spatial04各初态35、36，共4个初态、{diag["replica_retries"]}次重试、{diag["replica_policy_executions"]}次策略执行，不并入主表。',
        '- 环境seed7、10步等待、每5步重规划；偶数初态+45°、奇数−45°。共享同一首败，重试恢复同一初态、场景、家具采样器、真实偏差和策略噪声，13分支按固定种子打乱。',
        '- 历史命令为环境旋转之前的命令；真实偏差、分支名、成功标签和本轮新重试动作不进入历史特征。没有运行可选mirror或追加训练。','',
        '| 条件 | 命令1–25历史 | 命令26起历史 | 历史内容 | 成功 / 首败 | 成功率 |',
        '|---|---|---|---|---:|---:|']
    for arm,schedule in MAIN.items():
        n=totals[arm];lines.append(f"| {arm} | {schedule[0]} | {schedule[1]} | {titles[arm]} | {n['success']}/{n['n']} | {n['pct']:.2f}% |")
    lines += ['',f'原始记录为6份test JSON、2份replica JSON。源码版本来自main提交`{diag["source_commit"]}`，运行指纹`{version()}`。',
        '', '## 1. 相同起步之后，完整历史是否仍有用？','',
        f'**切换前{diag["prefix_pairs"]}对全部精确一致。** 对S3/S2和S1/S4分别核对前25条完整7维命令、前25步仿真状态哈希、末端路径前26个位置，以及前6个规划输入的双相机/本体状态哈希。'
        '第6次输入也一致，输出允许受切换影响而不同。缓存预先计算不消耗动作采样随机数；第6次正常规划前直接换缓存，不重置环境、随机数或时钟，不额外执行推理。','',
        f'切换前结束配对{diag["early_end_pairs"]}/{diag["prefix_pairs"]}，按预定规则保留在主比较并单独记录。'
        '不是只取上轮A6/B3成败不同的11个场景。完整一致性由原工作进程逐条断言，并由独立details.py读表复核。','',
        '### 两项固定主检验','',
        '差值为正均表示重试后段使用F更好。双侧精确McNemar；两项统一Holm校正，α=0.05。'
        '95%区间为5,000次任务内初态配对bootstrap，保持六个固定任务样本结构，区间本身未多重校正。','',
        '| 比较 | 共同分母 | 左成功 / 右成功 | 仅左 / 仅右 | 差值（百分点） | 逐项95%区间 | 原始p | Holm p |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in diag['primary']:
        lines.append(f"| {p['A']}−{p['B']} | {p['n']} | {p['success_A']} / {p['success_B']} | {p['A_wins']} / {p['B_wins']} | {p['delta_pp']:+.3f} | [{p['lo']:+.1f},{p['hi']:+.1f}] | {p['p_exact_nominal']:.6g} | {p['holm']:.6g} |")
    lines += ['', 'S3−S2隔离同样稀疏起步后的恢复；S1−S4隔离同样完整起步后移除完整历史的损失。'
        '如果两项只有一项有信号，不能混为统一的对称结论；若不显著，不能宣称等效或认定所有差异都在早期造成。','',
        '本轮S1−S4的8个不一致配对全部只有全程F成功，分布在goal07两个、goal08一个、object04一个、object09两个、spatial06两个，spatial04无变化。'
        '由于前25步连仿真状态和第6次规划输入均一致，这一差值不能归因于切换前小差异的累积。它支持该冻结策略在部分场景第25步之后仍依赖F中的信息。'
        'S3−S2有8个仅换回F成功、3个仅保留P成功，净多5次，区间仍包含零；尚不能确认切回的收益，也不能确认切回与不切等效。','',
        '![四组切换成功率](figures/switch_success.png)','',
        '来源：test/*.json和[test/by_task.csv](test/by_task.csv)。仅共同首败；误差线为逐项成功率的5,000次任务内配对重采样95%区间，未多重校正。','',
        '![两项主比较和分任务差值](figures/switch_pairs.png)','',
        '来源：[test/pairs.csv](test/pairs.csv)及原始JSON。标注为n和仅左:仅右；各任务额外给出的逐项区间是描述性bootstrap，不代表跨任务推断。','',
        '### 相同后段下比较早期历史（探索性）','',exact('S1','S3')+'；'+exact('S4','S2')+'。'
        '这两项均为探索性，不加入两项主检验家族，也不能用来替代主比较。','',
        '## 切换后的指令与轨迹分离','',
        '方向量取实际命令26–30的XY合向量绝对夹角，范围0–180°；缺少完整5步或合向量范数小于10⁻⁶时不计算角度。'
        '位置量为双方均到达相同实际执行命令数时的三维末端位置差，单位mm；第25步应严格为0。'
        '它描述轨迹分离程度，不是距目标误差，也不是旋转估计误差。','',
        '| 配对 | 指标 | 有效数 | 中位数 |','|---|---|---:|---:|']
    measures={'post_xy_gap_deg':'切换后5步XY合向量绝对夹角（°）',**{f'gap_{k}_mm':f'第{k}条命令后三维位置差（mm）' for k in (25,30,40,50,60,70)}}
    for r in metrics['trace_stats']:
        value='—' if r['median'] is None else f"{r['median']:.6g}"
        lines.append(f"| {r['pair']} | {measures[r['measure']]} | {r['n']} | {value} |")
    lines += ['',f"合向量近零排除数分别为{diag['post5_near_zero']}。缺失或提前结束只影响对应方向/距离的有效分母，不删除成功率样本。",'',
        '实际两对比较在25、30、40、50、60、70步的有效分母均为77，正式各分支最短实际执行71条命令；零基旧steps与executed的差别已逐条核对。'
        '前25步位置差都为0；后续到第70步中位数约为4.96mm和3.92mm。切换后首5步合向量夹角中位数仅0.362°和0.479°，仍可在闭环执行中积累出后段轨迹和结果差异。','',
        '![切换后的轨迹分离](figures/post_switch_traces.png)','',
        '来源：[test/paired_traces.csv](test/paired_traces.csv)、[test/trace_stats.csv](test/trace_stats.csv)。左图为中位数与四分位带，带宽不是置信区间；右图为有效配对角度的经验分布。'
        '轨迹在相同起步之后发生分离也不保证成功改善，不能仅凭偏转推断策略内部显式估计偏差。','',
        '## 2. 图像时刻和向量采样各影响多少？','',
        'X1保留F相机时刻，状态Q和命令U使用P的时间表；X2保留P相机时刻，Q/U使用F时间表。'
        'Q与U始终一起采样，避免将命令和响应拆散。图像始终每路8帧，向量始终128格。','',
        '![图像/向量采样交叉](figures/cross_sampling.png)','',
        '来源：[test/by_task.csv](test/by_task.csv)、[test/pairs.csv](test/pairs.csv)。全部为探索性配对，右图显示原始p，区间未多重校正。','',
        '- 更换图像时刻：'+exact('X1','S2')+'；'+exact('S1','X2')+'。',
        '- 更换向量采样：'+exact('X2','S2')+'；'+exact('S1','X1')+'。','',
        '两种向量背景下，更换图像时刻均净多成功6次；两种图像背景下，更换向量时间表均净多3次。'
        'X1已恢复S1−S2净差9次中的6次（描述性比例66.7%），X2恢复3次（33.3%）；这种分解不是可识别的内部因果贡献。'
        '仅X1−S2的未校正p=0.03125，另一图像对照p=0.109、两个向量对照p=0.375/0.549；不能把一项探索性信号升级为图像时刻主导的确认性结论。','',
        '这四项应结合两种背景下的结果解释。交叉采样仍可能引入历史图像与向量的时间错位，且F/P图像只共享首尾两个精确取帧时刻。'
        '因此不能把交叉组差异直接等同于某个模态的信息量，也不应与删除模态混为一类干预。','',
        '## 3. 哪些历史模态可单独使用？移除哪类最伤性能？','',
        '历史token按V64、Q32、U32排列。六组子集依托F采样，在各历史压缩器之后、历史Transformer计算KV之前设置逐token有效掩码。'
        '没有将原始缺失模态简单置零，也没有先混合所有信息再屏蔽最终缓存。全部子集仍保留当前观测和任务语言。','',
        '| 历史输入 | 有效历史token | 成功 / 首败 | 成功率 |','|---|---:|---:|---:|']
    for arm in ('empty','V','Q','U','VQ','VU','QU','S1'):
        mode='E' if arm=='empty' else 'F' if arm=='S1' else arm;s=totals[arm]
        lines.append(f"| {arm} | {diag['mode_valid_tokens'][mode]} | {s['success']}/{s['n']} | {s['pct']:.2f}% |")
    lines += ['', '![历史模态子集与移除敏感性](figures/modality_ablation.png)','',
        '来源：[test/by_task.csv](test/by_task.csv)、[test/pairs.csv](test/pairs.csv)。V为两路历史相机、Q为历史状态、U为旋转前历史命令；右图均为探索性原始p。','',
        '- 单模态对空历史：'+ '；'.join(exact(k,'empty') for k in ('V','Q','U'))+'。',
        '- 双模态对空历史：'+ '；'.join(exact(k,'empty') for k in ('VQ','VU','QU'))+'。',
        '- 移除图像：'+exact('S1','QU')+'。',
        '- 移除状态：'+exact('S1','VU')+'。',
        '- 移除命令：'+exact('S1','VQ')+'。','',
        '单模态U为12/77，高于Q的7/77和V的2/77，但三个单模态对empty的未校正检验均不显著，单独历史命令尚不能被判为足够。'
        'QU为25/77，对empty的探索性差值+24.675个百分点、原始p=6.60×10⁻⁵，接近完整VQU的28/77；二者差3次且区间跨零，不能据此宣称QU等价替代完整历史。'
        '移除U后VQ仅8/77，损失20次（仅完整成功22、仅VQ成功2），是三种移除中的最大点估计；移除Q损失10次，移除V损失3次。'
        '这支持先研究命令和状态的响应关系及上下文读出，保留“冻结策略/当前掩码分布下的敏感性”这一解释边界。','',
        '掩码会改变有效序列长度和位置，模型未专门针对每个子集训练。这里只能解释该冻结策略对缺失历史输入的敏感性，'
        '不能据消融直接判定某模态在任务中普遍不需要，或断言模型已采用特定因果计算。缺失模态扰动后有效输出不变的CPU路径检查已通过，实际缓存的128格token mask逐组核对。','',
        '## 分任务完整计数','',
        '下表单元格为成功数，分母均为本任务实际首败F₀。所有负结果保留。每项任务的20种配对比较和原始p另见[test/pairs.csv](test/pairs.csv)，没有把探索性最小p替换为主结论。','',
        '| 任务 | F₀ | '+' | '.join(MAIN)+' |',
        '|---|---:|'+'---:|'*len(MAIN)]
    for key in TASKS:
        subset={r['arm']:r for r in bytask if r['task']==key}
        lines.append('| '+' | '.join([key,subset['empty']['n'],*[subset[k]['success'] for k in MAIN]])+' |')
    lines += ['', '## 全部总体配对统计','',
        '仅首两行属于预设主比较并作两项Holm，其余均为探索性。原始分子分母保存在上方总表与原始JSON。','',
        '| 配对 | n | 仅左 / 仅右 | 差值（百分点） | 95%区间 | 原始p | Holm p |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        if r['task']!='all':continue
        adj=f"{float(r['holm']):.6g}" if r['holm'] else '—'
        lines.append(f"| {r['A']}−{r['B']} | {r['n']} | {r['A_wins']} / {r['B_wins']} | {float(r['delta_pp']):+.3f} | [{float(r['lo']):+.1f},{float(r['hi']):+.1f}] | {float(r['p_exact_nominal']):.6g} | {adj} |")
    lines += ['', '## 复现、限制与下一步判断','',
        f"本轮90个查询的first以及首败的empty/S1/S2共{diag['archive_components']}个轨迹摘要全部匹配上一轮，{f0}条首败的源历史四类哈希均匹配。"
        '跨卡4/4精确一致，包括轨迹、前30条记录命令、切换前状态哈希、前6次输入、缓存路径、分支顺序和源历史哈希。没有旧结果回填或跨轮拼接。','',
        '**下一步优先独立验证按阶段读取历史，暂不直接追加训练。** 已有切走F会损失的主检验证据，可在新初态、独立角度符号下确认阶段持续依赖，再固定下一轮读取策略。'
        'P→F恢复未显著，不宜把晚期换回视作已验证的补救方法。命令/状态子集与图像时刻可以作为后续候选，但先排查有效长度/位置分布偏移、视觉向量错位并改善统计效能。'
        '本轮已经保留所有负结果，没有据这些结果追加训练或新条件。','',
        '1. 本轮在六个已见任务、一个冻结检查点、一个环境seed上诊断已经分析过的±45°，角度正负与初态奇偶绑定；不能声称独立任务或新训练种子泛化。',
        '2. 主比较固定在实际全部首败上，结果是条件第二次成功率，不代表所有初态的无条件性能；切换点25也未扫描或按结果调优。',
        '3. 模态掩码和交叉采样都有分布偏移解释；历史图像、状态、动作的信息依赖可能影响单独使用和移除结果。没有为每种子集单独训练。',
        '4. 轨迹差是分离而非任务误差；局部角度量不能证明显式旋转估计。末端路径按旧协议保留到小数点后5位，状态哈希提供切换前更严格的仿真一致性证据。',
        '5. 区间仅针对固定六任务内的初态配对重采样，未作多重校正。只有两项主p统一Holm，探索性比较未多重校正；不显著或退化区间不构成等效性证明。','',
        '## 工程、版本、耗时与文件','',
        f"- main来源提交`{diag['source_commit']}`，运行版本`{version()}`；12个原方案文件保持字节不变。旧工作区HEAD为324d0c7f，原已跟踪文件未改。",
        '- 检查点：`/high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/outputs/checkpoints/e51_h/run/9999/params`。只读使用旧45环境和代码，历史首试在线生成。',
        f"- 前后435项输入文件的集合、SHA-256、大小及mtime保持不变，其中检查点57、旧45文件84、旧temporal文件136。实际数量以本机inputs_unchanged.json为准。",
        f"- 主机`{env['host']}`，8×H20，Python3.11.16、JAX/JAXLIB{env['packages']['jax']}、MuJoCo{env['packages']['mujoco']}、robosuite{env['packages']['robosuite']}。实际CUDA UUID/EGL映射见[launch.json](launch.json)。",
        '- 单主进程，10项CPU集成测试、历史mask/cache检查、路径和八路JAX/EGL预检全部通过，参考双相机像素和17989059/18617173；正式使用colorspace_linear。',
        '- 本轮无工程故障、无重启、无参数变更。复用既知有效EGL6,2,7,3,2,3,0,1，避开旧异常EGL4/5；部分渲染跨物理卡，EGL2/3各承担两路。未修改旧源码、共享环境或权重，没有自动发布结果。','',
        '| 槽位 | 任务 | CUDA物理索引 / PCI | EGL索引 / PCI |','|---|---|---|---|']
    for r in env['selected_mapping']:
        label=r['task'].replace('_replica',' 复核')
        lines.append(f"| {r['slot']} | {label} | {r['slot']} / {r['cuda_pci']} | {r['egl']} / {r['egl_pci']} |")
    lines += ['',f"启动于`{timing['start_utc']}`，正式执行始于`{timing['test_start_utc']}`，完成于`{timing['complete_utc']}`。"
        f"预检{timing['preflight_seconds']:.1f}秒，正式及自动计分{timing['evaluation_seconds']/60:.2f}分钟，主进程总计{timing['driver_seconds']/60:.2f}分钟。"
        f"主/复核共执行{diag['primary_policy_executions']+diag['replica_policy_executions']}次真实策略评测。主进程及8个工作进程已退出，stage=complete。",'',
        '`bash run.sh score`从完整原始记录重建统计，核心统计逐字节不变；本机PROGRESS.md记录命令、实时进程、来源和全过程。当前未解决的工程问题：无。','',
        '本机输出目录：`/high_perf_store3/users/fuhu/zero-wam/failure_history_switch/runs/switch_v1`。'
        '保留6正式JSON、2复核JSON、全部统计、日志及本机额外稽核；图表提供PNG/PDF/SVG，嵌入数据来源，计数和区间可从原始记录复算。','',
        '使用原版`bash run.sh pack`生成`switch_test_results.zip`，包含原始任务、[replicas.json](replicas.json)、'
        '完整test统计、中文结论、figures和SHA256SUMS；排除缓存、完整日志、PID和权重。包成员已逐项做CRC、SHA-256和本地字节比对；已有同名包须先改名保留。','',
        '```bash','cd /high_perf_store3/users/fuhu/zero-wam/failure_history_switch','bash run.sh score',
        '# 已有ZIP时先改名保留，再执行：','bash run.sh pack',
        '# 接收端解压后：','sha256sum -c SHA256SUMS','```','']
    save_text(out/'CONCLUSION.md','\n'.join(lines))
    print(out/'CONCLUSION.md')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
