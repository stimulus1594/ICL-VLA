"""Ground the defense outline and source assets; do not generate slide pages."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FIG = OUT / "assets/figures"
FIG.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT / ".mplconfig")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family":[font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":13,"svg.fonttype":"none"})
BLUE, RED, GRAY, PURPLE = "#004A9F", "#B5121B", "#858F9E", "#655C88"
COL = {"B":GRAY,"G":BLUE,"R":PURPLE,"K":RED}
SOURCES = {}


def remember(p):
    p = p.resolve()
    data = p.read_bytes()
    SOURCES[str(p)] = {"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)}


def read(p):
    remember(p)
    return json.loads(p.read_text())


def save_plot(fig, name):
    fig.tight_layout(pad=1.8)
    for ext in ("png","svg"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=180,facecolor="white")
    plt.close(fig)


def quiet(ax):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CBD3DF")
    ax.grid(axis="y",color="#E6EAF0",linewidth=.8,zorder=0)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)


def primary_plot(n, perturb):
    fig,ax = plt.subplots(figsize=(10.5,5.2))
    for i,m in enumerate("BGRK"):
        for s,offset,hatch in [(42,-.19,""),(43,.19,"///")]:
            r=n["main"][f"{m}_s{s}_{perturb}"]
            ax.bar(i+offset,r["pct"],width=.33,color=COL[m],hatch=hatch,edgecolor="white" if s==42 else "#2F3E52",lw=.5,zorder=2)
            ax.text(i+offset,r["pct"]+2,f"{r['success']}/{r['n']}",ha="center",fontsize=11,rotation=45)
    ax.set(xticks=range(4),xticklabels=["B\n无示范","G\n全局示范","R\n同阶段随机","K\n同阶段相似度"],ylim=(0,90),ylabel="成功率（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#C0CAD6",label="训练种子42"),Patch(facecolor="#C0CAD6",edgecolor="#2F3E52",hatch="///",label="训练种子43")],loc="upper right",frameon=False)
    quiet(ax)
    save_plot(fig,"primary_"+perturb)


def main():
    old=ROOT/"pi05_micro_video/research_figures"
    source=read(old/"source_manifest.json")
    matching=0
    for rel,info in source["files"].items():
        f=ROOT/rel
        if hashlib.sha256(f.read_bytes()).hexdigest()!=info["sha256"]:
            raise RuntimeError(f"Source changed: {rel}; refresh evidence before building the outline")
        matching+=1
    n=read(old/"numbers.json")
    micro_eval_files = [str(f) for role in ("vfmwb", "gdmxb", "report")
                        for f in (ROOT/"pi05_micro_video"/role).rglob("task_*.json")]
    if micro_eval_files:
        raise RuntimeError("New multiframe results found: review them before labeling this experiment as pending")
    remember(old/"primary_trials.csv")
    rr=list(csv.DictReader((old/"primary_trials.csv").open()))
    assert len(rr)==5600
    for key,r in n["main"].items():
        m,s,p=key.split("_",2)
        rows=[x for x in rr if x["model"]==m and x["train_seed"]==s[1:] and x["perturb"]==p]
        assert len(rows)==r["n"] and sum(int(x["success"]) for x in rows)==r["success"]
    for p in ("none","shift10"):
        primary_plot(n,p)

    fig,ax=plt.subplots(figsize=(10.5,5.3))
    for m in "GK":
        for seed,marker,line in [(42,"o","-"),(43,"s","--")]:
            vals=[n["main"][f"{m}_s{seed}_{p}"]["pct"] for p in ("none","shift5","shift10")]
            ax.plot([0,5,10],vals,color=COL[m],marker=marker,linestyle=line,linewidth=2,markersize=8,label=f"{m} · 种子{seed}")
    ax.set(xticks=[0,5,10],xlabel="物体位移（cm）",ylabel="成功率（%）",ylim=(0,80))
    ax.legend(frameon=False,ncol=2)
    quiet(ax)
    save_plot(fig,"layout_shift")

    fig,axs=plt.subplots(1,2,figsize=(11.5,4.8),sharey=True)
    for a,task in zip(axs,["O1","O2"]):
        for i,m in enumerate("BGRK"):
            for seed,dx,hatch in [(42,-.19,""),(43,.19,"///")]:
                r=n["main"][f"{m}_s{seed}_swap"]["tasks"][task]
                a.bar(i+dx,r["pct"],.33,color=COL[m],hatch=hatch,edgecolor="white" if seed==42 else "#2F3E52",lw=.5)
                inside = r["pct"] >= 80
                a.text(i+dx,r["pct"]-3 if inside else r["pct"]+2,f"{r['success']}/50",ha="center",rotation=90,
                       fontsize=10,va="top" if inside else "bottom",color="white" if inside else "#111111")
        a.set(xticks=range(4),xticklabels=list("BGRK"),ylim=(0,100),title=task)
        quiet(a)
    axs[0].set_ylabel("成功率（%）")
    save_plot(fig,"swap_by_task")

    h=n["historical_cfstar_intervention_seed42"]
    keys=["correct","replace_actions","replace_images"]
    fig,ax=plt.subplots(figsize=(10.5,4.8))
    for i,k in enumerate(keys):
        y=2-i
        r=h[k]
        ax.barh(y,r["pct"],.55,color=[BLUE,RED,PURPLE][i])
        ax.text(r["pct"]+2,y,f"{r['success']}/{r['n']}",va="center",fontsize=14)
    ax.set(yticks=[2,1,0],yticklabels=["正确示范","仅替换示范动作","仅替换示范图像"],xlim=(0,90),xlabel="成功率（%）")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0)
    save_plot(fig,"historical_intervention")

    ci={}
    suites=[("libero_spatial",3),("libero_spatial",8),("libero_object",7),("libero_object",5)]
    roots={"均匀":ROOT/"layout_test/outputs/eval/cf_a2", "关键帧":ROOT/"ctx_index/outputs/eval/ci_k",
           "局部窗口":ROOT/"ctx_index/outputs/eval/ci_l", "全局＋局部":ROOT/"ctx_index/outputs/eval/ci_gl"}
    for name,base in roots.items():
        ci[name]={}
        for perturb in ["none","shift10"]:
            k=0
            for suite,tid in suites:
                d=read(base/perturb/suite/f"task_{tid:02d}.json")
                assert d["num_trials"]==50 and sorted(t["init_state"] for t in d["trials"])==list(range(50))
                assert d["args"]["seed"]==7 and d["args"]["replan_steps"]==5 and d["args"]["layout_eval"]=="layout_m1"
                assert d["num_success"]==sum(t["success"] for t in d["trials"])
                k+=d["num_success"]
            ci[name][perturb]={"success":k,"n":200,"pct":k/2}
    fig,ax=plt.subplots(figsize=(10.5,5.2))
    for i,(name,result) in enumerate(ci.items()):
        for p,dx,col in [("none",-.19,BLUE),("shift10",.19,RED)]:
            r=result[p]
            ax.bar(i+dx,r["pct"],.33,color=col,label=("原布局" if p=="none" else "位移10cm") if i==0 else None)
            ax.text(i+dx,r["pct"]+1.8,f"{r['success']}/200",rotation=45,ha="center",fontsize=11)
    ax.set(xticks=range(4),xticklabels=list(ci),ylim=(0,95),ylabel="成功率（%）")
    ax.legend(frameon=False,loc="upper right")
    quiet(ax)
    save_plot(fig,"ctx_index_seed42")

    crop_sources=[("background_scene", "01_background_problem.png", (1080,330,2040,1410)),
                  ("retrieval_pipeline", "03_method.png", (80,290,3120,800)),
                  ("temporal_motivation", "02_motivation.png", (80,330,3120,1050)),
                  ("micro_variants", "03_method.png", (90,800,2050,1660))]
    transforms=[]
    for name,filename,crop in crop_sources:
        src=old/filename
        remember(src)
        with Image.open(src) as image:
            image.crop(crop).save(FIG/f"{name}.png")
        transforms.append({"asset":str(FIG/f"{name}.png"),"source":str(src),"operation":"crop only","box":crop})

    pages=[
      ("面向机器人操作的示范条件上下文学习", "封面", "以任务与问题定位研究，避免把阶段性成果包装成完整解决方案。",
       ["副标题：π0.5的示范索引与时序信息研究。","性质：阶段性研究汇报，采用论文答辩风格。","核心范围：研究背景、动机、方法、实验结果与下一步验证。"], [], "项目任务书与研究报告"),
      ("研究主线：从示范条件策略到受控时序消融", "研究总览", "先交代已有证据和尚未回答的问题。",
       ["目标：利用支持示范提升留出任务、物体与布局条件下的闭环表现。","已有证据：前轮G在原布局与位移条件高于K，种子间差异明显。","研究假设：局部微示范的过程画面可能不足，但尚未证明是差距来源。","验证路径：固定检索，以REP3对照VID3，分离新增时间内容与图片数量。"], [], "numbers.json；pi05_micro_video/GOAL.md"),
      ("研究背景：支持示范与当前执行场景并不相同", "背景／概念解释", "讲清ICL需要迁移任务意图，同时依据当前场景生成动作。",
       ["支持示范提供任务过程、状态和动作信息。","当前观测决定目标位置与执行反馈。","原布局、位移与物体交换对应不同泛化压力。","本汇报讨论LIBERO既定留出条件，不直接外推到任意真实机器人任务。"], ["background_scene"], "原始布局评测协议；现有研究背景示意图"),
      ("研究基础：全局上下文、选帧索引与片段检索", "研究定位／对比", "区分三类示范组织方式及本项目的承接关系。",
       ["ContextFlow式策略：将支持图像、状态、动作压缩为示范前缀，条件化连续动作生成。","ctx_index：在一条固定示范中比较均匀、关键帧、局部和全局加局部索引。","ICI-VLA启发：检索微示范，缩小当前阶段的参考范围。","本项目保留π0.5连续流匹配动作头，使用模拟器辅助阶段构建受控检索研究。"], [], "contextflow/model.py；ctx_index/GOAL.md；ici_vla/GOAL.md"),
      ("研究问题：检索相关片段，是否足以改善闭环适应？", "动机／问题拆解", "把选片段、看内容和适应场景区分为三个科学问题。",
       ["检索相关性：候选是否与当前阶段及任务需求相关？","内容充分性：起始画面是否足够表达局部状态变化？","策略使用方式：是否依据当前场景调整动作，而非依赖支持轨迹？","受控设计：本轮只改变策略看到的支持图像时间维。"], ["temporal_motivation"], "当前代码输入；本轮任务书第0、1、4节"),
      ("策略骨架：128个示范令牌条件化连续动作生成", "方法／模型架构", "说明已实现的多模态前缀和当前观测直连路径。",
       ["两路支持图像各压缩32令牌，起始状态32，片段动作32，总128。","当前双相机和任务／子任务文本直接输入上下文前缀，当前连续状态进入动作专家。","示范块不能看当前块，当前块可看示范；动作专家读取前缀条件。","动作块50步，连续流采样10步，只执行前5步再重规划。"], ["retrieval_pipeline"], "ContextFlow.embed_micro_demo/prefix/sample_actions；PSRPolicy.infer"),
      ("前序结果：仅改变固定示范的索引未测出稳定收益", "数据证据", "用ctx_index结果说明选帧位置不是已证实的主要解决路径。",
       ["种子42原布局：均匀138/200、关键帧130/200、局部100/200、全局加局部133/200。","位移10cm：对应68/200、63/200、44/200、50/200。","该页为固定示范内索引实验，与后面的PSR跨片段库检索分别报告。","这里的关键帧索引不等于PSR的K检索，名称必须区分。"], ["ctx_index_seed42"], "本次从32个原始结果JSON重算；ctx_index报告"),
      ("方法一：模拟器辅助阶段的微示范索引库", "方法／检索流程", "展示允许库、同阶段过滤和余弦前三段的真实作用范围。",
       ["训练库来自36个任务的360条建库轨迹，形成12765个条目。","主过滤为stage_type，不是task_id；候选可来自不同任务。","冻结RD-Encoder以当前观测、任务／子任务和状态文本形成查询，取余弦前三段。","每段提供起始顶部图、腕部图、一个状态和25步动作，每5步重新检索。"], ["retrieval_pipeline"], "data/library/entries.json；psr/rank.py；PSRPolicy.infer"),
      ("实验设计：B/G/R/K采用匹配的数据与评测条件", "协议／对照矩阵", "解释公平对照与各方法信息差异。",
       ["B：无示范；G：本任务完整示范；R：同阶段随机三段；K：同阶段相似度前三段。","训练种子42/43，最终19999步检查点，20k训练步、batch32。","评测seed7，每任务50初始状态；原布局及位移每种子200次，交换仅O1/O2共100次。","G/R/K使用L1；阶段来源oracle_stage，不算自主阶段识别成绩。"], [], "frozen_plan.json；112个主评测结果与布局记录"),
      ("结果一：原布局下全局示范G高于阶段检索K", "数据证据／双种子", "保留种子差异，而不只报合并平均值。",
       ["G：126/200、125/200；K：87/200、114/200。","K−G：种子42为−19.5个百分点，种子43为−5.5个百分点。","B为47/200、22/200；R为20/200、27/200。","结论限于既定四任务与两个种子，不宣称任意任务上的总体收益。"], ["primary_none"], "numbers.json；5600次逐回合主评测表"),
      ("结果二：布局位移降低成功率，且种子差异明显", "数据证据／扰动趋势", "展示泛化瓶颈与训练随机性都需要控制。",
       ["位移10cm时G为80/200、33/200，K为21/200、31/200。","K−G分别为−29.5和−1.0个百分点。","位移5cm时G为94/200、79/200，K为45/200、68/200。","多帧实验需要在相同训练种子内部比较，再检查两个种子方向是否一致。"], ["layout_shift"], "PSR同协议原布局／shift5／shift10原始评测"),
      ("结果三：交换成功集中于O2，合计分数会掩盖差异", "数据证据／逐任务", "防止把单个目标任务偏好解释为交换泛化。",
       ["O1：四方法双种子均为0/50。","O2：B为43/50、42/50；R为49/50、47/50。","G/K在O1、O2均为0/50。","必须拆任务报告，不能仅用交换合计宣称问题已解决。"], ["swap_by_task"], "numbers.json中逐任务swap结果"),
      ("诊断证据：历史CF*对动作替换比图像替换更敏感", "数据证据／独立干预", "提出策略使用示范信息的疑问，同时保留分布变化解释。",
       ["独立历史CF*种子42：正确示范138/200。","仅替换示范动作降至4/200，仅替换图像为129/200。","三条件使用同一模型检查点，其他示范部分保持对应条件不变。","替换可能引入分布变化；不能单独证明机制，也不与PSR混为同一训练协议。"], ["historical_intervention"], "layout_test/cf_a2；ctx_index/cf_a2_dact及cf_a2_dimg原始结果"),
      ("研究假设：微示范可能缺少中间与末端的过程画面", "动机／可证伪假设", "将已有观察转化为一个可受控验证的问题。",
       ["K每段视觉输入只有起始时刻，后续25步动作仍提供时序信息。","G覆盖完整轨迹的8个图像时刻，但它还拥有更长状态／动作输入。","因此G/K差距不能唯一归因于缺少过程画面。","在相同片段ID下加入对应中间与末端观测，检验局部视觉信息是否有益。"], ["temporal_motivation"], "PSR输入实现；本轮GOAL第1、2、4节"),
      ("方法二：F1／REP3／VID3／VID8的受控时间覆盖", "方法／消融矩阵", "清楚区分实际图片来源与名义时间位置。",
       ["F1：偏移0；REP3：实际源0/0/0，名义槽0/12/24。","VID3：真实偏移0/12/24；VID8：0/3/7/10/14/17/21/24。","三段×双相机，总图片数分别6、18、18、48；状态与25步动作不变。","关键比较VID3对REP3；末端24不自动代表执行完25步之后的状态。"], ["micro_variants"], "pi05_micro_video/GOAL.md第1、4、5节"),
      ("验证计划：先检验时间内容，再评估覆盖密度与成本", "评测计划／预注册比较", "说明什么结果才能支持研究假设。",
       ["主比较：VID3对REP3，主要指标为原布局与位移10cm。","辅助比较：VID3对F1；探索性比较VID8对VID3，同时报告成本。","两个训练种子，按任务／初始状态配对，报告差值、95%区间、McNemar及Holm校正。","当前未发现新多帧评测产物；不填写预期分数，也不以历史K代替重训F1。"], [], "本轮GOAL第6、9、10节；共享文件系统产物检查"),
      ("局限与后续：已知阶段条件下，仍需检验信息利用", "局限／研究路线", "明确目前能回答什么以及下一步的顺序。",
       ["阶段来自模拟器辅助，实际部署仍需独立研究阶段估计。","只有四个留出任务和两个训练种子，不构成任意新任务的总体结论。","固定128示范令牌可能限制新增画面信息的保留，需结合表示与成本诊断。","先完成本轮对照；再决定是否研究全局目标与局部片段结合，不把新因素混入本轮。"], [], "本轮任务书的固定条件、解释边界与完成标准"),
      ("总结与答辩讨论", "总结／Q&A", "用已证实、待验证、下一步三层收束汇报。",
       ["已证实：当前既定协议下，阶段相似度检索未超过全局示范。","待验证：补充支持示范的过程画面是否改善策略泛化。","关键设计：用REP3控制图片数量与结构，VID3隔离新增时间内容。","下一步：完成双种子主对照，并按任务、失败类型与计算成本解释结果。"], [], "本次证据汇总与预注册研究设计"),
      ("备份A：输入、令牌与检索规则核对", "备份／实现细节", "用于回答实现公平性和信息泄漏方面的问题。",
       ["G每条完整示范8图像时刻、128步状态与动作；K三槽、各起始双相机图／一状态／25动作。","各路压缩后固定128令牌；新图像不进入RD打分。","训练同查询同检索ID；闭环各策略依据自己的当前观测重新检索，ID可不同。","支持示范后续图像可读取，当前执行的未来图像与动作不可读取。"], [], "ContextFlow.embed_micro_demo；PSRPolicy.infer；本轮GOAL第4、5节"),
      ("备份B：数据来源与可追溯性", "备份／来源", "让评审能追溯每个数字和研究边界。",
       ["主结果：pi05_stage_retrieval/outputs/eval；四方法双种子，5600次主评测。","历史索引：ctx_index及layout_test；独立报告，不与PSR跨协议混比。","方法代码：psr/rank.py、policy.py、train_data.py、contextflow/model.py。","新多帧设计：pi05_micro_video/GOAL.md；研究方案与实测结果明确分开。"], [], "source_manifest.json；source_audit.json；assets_manifest.json"),
    ]
    outline=["# ICL–π0.5 研究汇报大纲（待确认）", "",
             "风格：用户指定的中文论文答辩风格。页数：20页，含18页主体与2页备份；建议讲述约20分钟。画幅16:9。",
             "本文件为codex-ppt的第一阶段大纲草稿，尚未生成幻灯片图片、最终deck_spec.json、speech.md或PPTX。",
             "个人、导师、单位名称及标志未提供，封面不虚构这些信息。",
             "请确认页数、内容与下列配图映射；蓝色用于方法结构、红色用于关键结论，白底正式学术排版。", ""]
    draft=[]
    for i,(title,role,intent,points,assets,evidence) in enumerate(pages,1):
        outline += [f"## Slide {i}: {title}","",f"- 页面角色：{role}",f"- 表达目标：{intent}","- 核心内容："]
        outline += ["  - "+s for s in points]
        outline += [f"- 科学依据：{evidence}","- 必须使用的源图："]
        if not assets:
            outline += ["  - 无；使用文本、结构化关系或表格组织，不能生成虚构结果。"]
        for asset in assets:
            outline += [f"  - `{asset}.png`：严格源素材；保留数据、坐标、标签、连线与语义，周边版式可适配答辩风格。", "", f"    ![{asset}](assets/figures/{asset}.png)", ""]
        outline.append("")
        draft.append({"slide_id":f"slide_{i:02d}","title":title,"role":role,"intent":intent,"key_points":points,
                      "required_images":[str(FIG/f"{asset}.png") for asset in assets],"evidence":evidence})
    (OUT/"outline.md").write_text("\n".join(outline))
    (OUT/"deck_spec.draft.json").write_text(json.dumps({"status":"draft; outline approval pending","title":"面向机器人操作的示范条件上下文学习",
          "language":"zh-CN","style_preset":"科研答辩风（用户已指定论文答辩风格）","aspect_ratio":"16:9",
          "slide_count":len(pages),"main_slides":18,"appendix_slides":2,"backend":"not selected",
          "slides":draft},ensure_ascii=False,indent=2)+"\n")
    remember(ROOT/"pi05_micro_video/GOAL.md")
    remember(ROOT/"pi05_stage_retrieval/GOAL.md")
    remember(ROOT/"ctx_index/GOAL.md")
    remember(ROOT/"ctx_index/outputs/report/REPORT.md")
    remember(ROOT/"ici_vla/GOAL.md")
    for src in ["psr/rank.py","psr/policy.py","psr/train_data.py","contextflow/model.py"]:
        remember(ROOT/"pi05_stage_retrieval/code"/src)
    manifest={"time_utc":datetime.now(timezone.utc).isoformat(),"asset_scope":"source figures only, not generated slide pages",
              "source_files":SOURCES,"transforms":transforms,"assets":{}}
    for f in FIG.glob("*.png"):
        with Image.open(f) as im:
            dims=list(im.size)
        manifest["assets"][f.name]={"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"size_px":dims}
    (OUT/"assets_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    (OUT/"source_audit.json").write_text(json.dumps({"old_manifest_matching_files":matching,"primary_trials":5600,
          "primary_cells":len(n["main"]),"ctx_index_seed42":ci,"micro_video_eval_files":micro_eval_files,
          "new_multiframe_status":"no evaluation artifacts found; design only","sources_verified":True},ensure_ascii=False,indent=2)+"\n")
    (OUT/"progress.json").write_text(json.dumps({"active_step":"1. source reading and outline approval",
          "skill_installation":"complete","source_audit":"complete","outline":"draft awaiting user approval",
          "visual_style":"user specified scientific defense","backend":"not selected","sample":"not generated",
          "full_deck":"not started","pptx":"not generated"},ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"outline":str(OUT/"outline.md"),"slides":len(pages),"source_assets":len(manifest["assets"]),
          "source_hashes_verified":matching,"ctx_index":ci,"final_slides_generated":False,"pptx_generated":False},ensure_ascii=False))


if __name__=="__main__":
    main()
