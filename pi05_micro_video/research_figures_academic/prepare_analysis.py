"""Prepare fig-analyze handoffs without choosing a style or rendering."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT / "pi05_micro_video/research_figures"
REV = "344406aee313ef874c495003cc7a060b5f9ff7a9"
BASE = "pi05_stage_retrieval/code/"
P = BASE + "psr/policy.py"
M = BASE + "contextflow/model.py"
T = BASE + "psr/train_data.py"
R = BASE + "psr/rank.py"


def component(id, label, role, responsibility, evidence, importance="primary"):
    return {"id": id, "label": label, "role": role, "figure_importance": importance,
            "responsibility": responsibility, "evidence": evidence}


def connection(a, b, kind, label, evidence):
    return {"from": a, "to": b, "kind": kind, "label": label, "evidence": evidence}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = json.loads((OLD / "source_manifest.json").read_text())
    verified = []
    changed = []
    for name, info in previous["files"].items():
        path = ROOT / name
        if not path.is_file():
            changed.append({"path": name, "reason": "missing"})
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != info["sha256"]:
            changed.append({"path": name, "reason": "changed", "actual_sha256": actual})
        else:
            verified.append(name)
    audit = {"checked_utc": datetime.now(timezone.utc).isoformat(),
             "source_manifest": str(OLD / "source_manifest.json"),
             "checked_count": len(previous["files"]), "matching_count": len(verified), "changes": changed}
    (OUT / "SOURCE_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    if changed:
        raise RuntimeError("Sources changed: inspect SOURCE_AUDIT.json before reusing results")
    numbers = json.loads((OLD / "numbers.json").read_text())
    c = [
        component("current_query", "当前观测与任务", "input_data", "当前双相机观测、任务指令与状态；不包含当前执行的未来观测。", [P+":PSRPolicy.infer"]),
        component("stage_adapter", "模拟器辅助阶段", "observation", "从模拟器信号维护阶段和子任务文字；不是自主视觉阶段识别。", [P+":PSRPolicy.set_task", BASE+"psr/adapter.py:StageAdapter"]),
        component("support_library", "允许的示范片段库", "memory", "训练库与当前留出任务允许的支持回合；L1不加入其他留出任务支持。", [P+":PSRPolicy.set_task"]),
        component("stage_filter", "同阶段候选过滤", "processor", "按stage_type过滤允许条目，不按task_id硬筛。", [R+":candidates"]),
        component("rd_encoder", "冻结检索编码器", "encoder_backbone", "编码当前查询及候选起始信息；额外中后帧不改变本轮检索打分。", [P+":PSRPolicy.infer", "pi05_micro_video/GOAL.md:4.1"]),
        component("cosine_ranker", "余弦相似度前三段", "decision", "在同阶段候选中按余弦降序取3段，同分按segment_id稳定排序。", [R+":top_k"]),
        component("micro_support", "微示范内容", "input_data", "三个槽；每槽起始双相机图、一个起始状态、25步动作；末尾有效长度与mask保留。", [T+":micro_demo"]),
        component("support_vision", "示范视觉特征", "encoder_backbone", "共享SigLIP编码支持图像，示范分支stop_gradient；不能因此称整个视觉编码器冻结。", [M+":ContextFlow.embed_micro_demo"]),
        component("image_compressor", "图像压缩", "fusion_interaction", "两路相机分别压缩，各输出32个令牌；槽号与相机标记保留。", [M+":ContextFlow.embed_micro_demo", M+":MicroPerceiver"]),
        component("state_compressor", "状态压缩", "fusion_interaction", "三个起始状态压缩为32令牌；不是每段25步未来状态。", [M+":ContextFlow.embed_micro_demo"]),
        component("action_compressor", "动作压缩", "fusion_interaction", "三段25步动作压缩为32令牌，段ID和段内步号不能混成单条75步轨迹。", [M+":MicroPerceiver", M+":ContextFlow.embed_micro_demo"]),
        component("demo_prefix", "128个示范令牌", "fusion_interaction", "两路图像64、状态32、动作32，合计128；空槽与无示范正确mask。", [M+":ContextFlow.embed_micro_demo"]),
        component("current_tokens", "当前图像与文本令牌", "encoder_backbone", "当前图像和任务/子任务文本进入同一上下文前缀；与检索编码器区分。", [M+":ContextFlow.embed_current", M+":ContextFlow.prefix"]),
        component("continuous_state", "当前连续状态令牌", "input_data", "当前策略状态经连续状态投影进入动作专家；与检索器的状态文本输入区分。", [M+":ContextFlow._embed_actions", M+":ContextFlow.sample_actions"]),
        component("context_expert", "上下文专家", "model", "处理示范块和当前块；当前块可看示范，示范块不能看当前块。", [M+":ContextFlow.prefix", M+":module docstring"]),
        component("action_expert", "连续流匹配动作专家", "task_head", "动作专家读取前缀及带噪动作，预测连续流；不改为离散动作分类。", [M+":ContextFlow._embed_actions", M+":ContextFlow.compute_loss", M+":ContextFlow.sample_actions"]),
        component("action_block", "50步动作块", "output", "反归一化后只执行前5步，再重规划。", [P+":PSRPolicy.infer", "pi05_stage_retrieval/outputs/frozen_plan.json:eval"]),
        component("environment", "当前执行环境", "deterministic_execution", "执行策略动作并反馈新的当前观测与阶段信号。", [BASE+"psr/adapter.py:StageAdapter", P+":PSRPolicy.infer"], "secondary"),
        component("global_support", "全局示范G", "input_data", "对照路径：本任务允许库中固定完整示范，8时刻画面、128步状态/动作；独立训练，不与K混合。", [P+":PSRPolicy.set_task", T+":global_demo"], "secondary"),
    ]
    edges = [
        connection("environment","current_query","feedback","最新当前观测",[BASE+"psr/adapter.py:StageAdapter"]),
        connection("environment","stage_adapter","feedback","模拟器阶段信号",[BASE+"psr/adapter.py:StageAdapter"]),
        connection("stage_adapter","stage_filter","executed","当前阶段类型",[P+":PSRPolicy.candidates"]),
        connection("stage_adapter","rd_encoder","executed","子任务文本",[P+":PSRPolicy.infer"]),
        connection("support_library","stage_filter","executed","允许条目",[P+":PSRPolicy.set_task", R+":candidates"]),
        connection("current_query","rd_encoder","executed","当前查询",[P+":PSRPolicy.infer"]),
        connection("rd_encoder","cosine_ranker","executed","查询向量与候选起始向量",[BASE+"psr/rd_server.py", R+":top_k"]),
        connection("stage_filter","cosine_ranker","executed","候选ID",[P+":PSRPolicy.infer"]),
        connection("cosine_ranker","micro_support","executed","三个片段ID及读取内容",[P+":PSRPolicy.infer", T+":micro_demo"]),
        connection("micro_support","support_vision","executed","起始双相机图像",[M+":ContextFlow.embed_micro_demo"]),
        connection("support_vision","image_compressor","executed","图像特征与槽号",[M+":ContextFlow.embed_micro_demo"]),
        connection("micro_support","state_compressor","executed","每槽起始状态",[M+":ContextFlow.embed_micro_demo"]),
        connection("micro_support","action_compressor","executed","每槽25步动作",[M+":ContextFlow.embed_micro_demo"]),
        connection("image_compressor","demo_prefix","executed","两路各32令牌",[M+":ContextFlow.embed_micro_demo"]),
        connection("state_compressor","demo_prefix","executed","32令牌",[M+":ContextFlow.embed_micro_demo"]),
        connection("action_compressor","demo_prefix","executed","32令牌",[M+":ContextFlow.embed_micro_demo"]),
        connection("current_query","current_tokens","executed","当前图像与任务文字",[M+":ContextFlow.embed_current"]),
        connection("stage_adapter","current_tokens","executed","子任务文字",[P+":PSRPolicy.infer"]),
        connection("current_query","continuous_state","executed","当前连续状态",[M+":ContextFlow._embed_actions", P+":PSRPolicy.infer"]),
        connection("continuous_state","action_expert","executed","投影后的状态令牌",[M+":ContextFlow._embed_actions"]),
        connection("demo_prefix","context_expert","executed","示范前缀",[M+":ContextFlow.prefix"]),
        connection("current_tokens","context_expert","executed","当前前缀",[M+":ContextFlow.prefix"]),
        connection("context_expert","action_expert","executed","前缀条件与共享注意力",[M+":ContextFlow.compute_loss"]),
        connection("action_expert","action_block","executed","连续动作采样与反归一化",[P+":PSRPolicy.infer"]),
        connection("action_block","environment","executed","仅执行前5步",["pi05_stage_retrieval/outputs/frozen_plan.json:eval"]),
    ]
    boundaries = ["oracle_stage是模拟器辅助条件，不表示自主阶段识别或绝对正确标签。",
                  "支持示范后续观测可读取；当前执行回合的未来观测、未来动作不可作为检索输入。",
                  "G与K是独立训练的对照模型，不是同一策略的两路融合。",
                  "拟议多帧图像采样位于检索之后；额外画面只进入策略。"]
    forbidden = ["新增过程画面已提高成功率", "缺少过程画面是G/K差距的唯一原因", "K必然在同任务中检索",
                 "示范动作序列没有时间信息", "G和K共享一套已训练权重", "VID8收益可独自归因于时间内容",
                 "交换任务泛化已经解决", "示范分支stop_gradient意味着整个SigLIP被冻结"]
    handoff = {"schema":"academic-figure/SemanticArchitecture@1", "source_revision":REV,
               "domain":"Robotics", "evidence_level":"high", "components":c,"connections":edges,
               "authority_boundaries":boundaries,"semantic_component_count":len(c),"visual_group_count":4,
               "peer_module_count":3,"figure_types":["Overall Framework","Concept/Motivation","Comparison/Ablation","Module Detail"],
               "forbidden_claims":forbidden}
    (OUT/"semantic_architecture.json").write_text(json.dumps(handoff,ensure_ascii=False,indent=2)+"\n")

    common={"priority":"must","authority_boundaries":boundaries,"secondary_context":[],
            "forbidden_claims":forbidden,"aspect_ratio":"16:9","final_width_mm":183,
            "style_profile_hint":None,"reference_assets":[],"open_questions":["style_selection=pending"],
            "confidence":"high","review_status":"pending"}
    figures=[
        {**common,"figure_id":"fig1_background","figure_type":"Concept/Motivation",
         "communication_goal":"理解示范条件ICL的目标：支持示范提供任务信息，当前观测决定在变化场景中的动作。",
         "claim_scope":["前轮G在原布局与位移下高于K；不推出单一成因。"],
         "hero_element":"固定支持示范与变化执行场景之间的适应问题",
         "required_nodes":["global_support","micro_support","current_query","action_expert","environment"],
         "required_connections":["current_query -> action_expert: executed","action_expert -> environment: executed"],
         "forbidden_connections":["global_support -> cosine_ranker","global_support -> micro_support"]},
        {**common,"figure_id":"fig2_motivation","figure_type":"Concept/Motivation",
         "communication_goal":"把检索相关性、视觉过程信息和视觉计算量三个因素分离。",
         "claim_scope":["局部片段当前仅起始画面，动作仍有时序。","VID3对REP3是新增时间内容的核心对照。"],
         "hero_element":"重复起始画面与真实三个时间位置的内容差异",
         "required_nodes":["global_support","micro_support","image_compressor"],
         "required_connections":[],"forbidden_connections":["planned_middle_end_images -> rd_encoder"]},
        {**common,"figure_id":"fig3_method","figure_type":"Overall Framework",
         "communication_goal":"看清已实现检索与压缩路径，以及拟议多帧输入在何处替换起始图像。",
         "claim_scope":["只改变支持图像时间维，固定检索、状态、动作和128示范令牌。","训练同查询同ID，闭环分叉后ID可不同。"],
         "hero_element":"检索之后的图像采样与分模态压缩",
         "required_nodes":[x["id"] for x in c if x["id"]!="global_support"],
         "required_connections":[f"{x['from']} -> {x['to']}: {x['kind']}" for x in edges],
         "forbidden_connections":["planned_middle_end_images -> rd_encoder","current_tokens -> demo_prefix","future_current_images -> rd_encoder"]},
        {**common,"figure_id":"fig4_results","figure_type":"Comparison/Ablation",
         "communication_goal":"比较B/G/R/K两个种子的实际结果，区分历史证据和未完成的多帧检验。",
         "claim_scope":["四方法双种子共5600次主评测。","交换成功的B/R仅来自O2；O1所有方法各种子均零。","新多帧方案未发现评测产物。"],
         "hero_element":"相同评测协议下各方法与种子的实测成功次数",
         "required_nodes":[],"required_connections":[],"forbidden_connections":[],
         "secondary_context":["独立历史CF*动作/图像替换，不与PSR混合统计。"]},
    ]
    plan={"schema":"academic-figure/FigurePlan@1","source_revision":REV,"venue":None,
          "sources":[str(OLD/"REPORT.md"),str(OLD/"numbers.json"),str(ROOT/"pi05_micro_video/GOAL.md"),
                     str(ROOT/"pi05_stage_retrieval/GOAL.md"),str(OUT/"semantic_architecture.json")],
          "figures":figures}
    (OUT/"figure_plan.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
    capabilities={"checked_utc":audit["checked_utc"],"native_image_tool_exposed":False,
                  "credential_variables_present":{k:bool(os.environ.get(k)) for k in ("GEMINI_API_KEY","GOOGLE_API_KEY","OPENAI_API_KEY")},
                  "executables":{k:bool(shutil.which(k)) for k in ("typst","chromium","chromium-browser","google-chrome","rsvg-convert","inkscape")},
                  "available_local_renderer":"existing Python vector/plot pipeline (Matplotlib SVG/PDF/PNG)",
                  "style_selection":"pending","render_attempted":False,
                  "blocking_input":"style number 1..6 or explicit request to let the agent choose; vector rendering may need selection if native generation is desired"}
    (OUT/"RENDER_READINESS.json").write_text(json.dumps(capabilities,ensure_ascii=False,indent=2)+"\n")
    lines=["# 新版科研配图：证据与四图计划", "",
           "本文件按 academic-figure-skills 的 fig-analyze 整理，不包含绘图提示词或新成图。", "",
           "## 研究问题与范围", "",
           "目标是基于π0.5的机器人示范条件ICL，在留出任务和布局变化时从支持示范提取可迁移信息。",
           "原有四部分范围保留：背景和问题、研究动机、方法、实验结果。",
           "本轮重新绘图使用新的FigurePlan/FigureSpec/RenderAudit流程；原图与已核对数据保留。", "",
           "## 证据核对", "",
           f"已重新核对旧数据清单中的全部 {len(verified)} 个来源文件，SHA256均相同。",
           f"检查源码版本：{REV}。核对策略实际调用、候选过滤与排序、示范读取、压缩和动作条件路径。",
           "本次是图示相关路径的定向审查，不声称完整审计了整个代码仓库。",
           "尚未发现新多帧评测文件；没有把F1/REP3/VID3/VID8填成已完成实验。", "",
           "## 科学结构", "",
           "当前双相机、任务/子任务和状态构成检索查询，冻结检索编码器对同阶段候选按余弦排序。",
           "K读取三段微示范；每段起始两图、一个状态和25步动作，主过滤不限定任务ID。",
           "图像分支经SigLIP，示范路径stop_gradient；图像两路各压缩32令牌，状态32、动作32，共128。",
           "当前图像和文本也直接进入策略前缀；连续流匹配动作专家预测50步，执行前5步并重规划。",
           "G是独立完整示范对照，固定本任务允许支持回合，不经过阶段相似度检索。", "",
           "## 权限与信息边界", "",
           "模拟器辅助阶段不是自主阶段识别；示范块不能读取当前观测块。",
           "可读已完整提供支持示范中的后续观测，不能偷看当前执行未来图像或动作。",
           "新增中间/末端画面只进入动作策略，不改变本轮检索器。", "",
           "## 四张图的读者问题", "",
           "1. 背景和问题：支持示范与当前场景不同，策略应迁移哪些信息？",
           "2. 研究动机：检索相关片段之后，图像内容与计算量是否仍限制效果？",
           "3. 方法：起始帧、重复帧和多时刻帧在什么位置进入策略，其他量怎样固定？",
           "4. 实验结果：G/K在不同种子与扰动下差多少，新多帧实验能否已有结论？", "",
           "## 实测结论与限制", "",
           "原布局G为126/200、125/200，K为87/200、114/200。",
           "位移10cm的G为80/200、33/200，K为21/200、31/200；种子差异不可忽略。",
           "交换测试G/K均零；B/R成功全部来自O2，O1均零。",
           "独立历史CF*正确示范138/200、只换动作4/200、只换图像129/200；不与PSR合并为同一协议。",
           "不能把缺少中后画面解释为唯一原因；VID3对REP3仍是待验证的主比较。", "",
           "## 交接文件与当前门槛", "",
           "- [科学架构](semantic_architecture.json)",
           "- [四图计划](figure_plan.json)",
           "- [来源核对](SOURCE_AUDIT.json)",
           "- [渲染能力与待确认项](RENDER_READINESS.json)",
           "- [六种风格选项](style_selection.json)", "",
           "风格尚未选定，因此没有生成最终FigureSpec，也未调用渲染器。",
           "当前会话没有暴露原生生图工具，也没有上述环境变量中的API凭据；本地标准矢量绘图链可用。", ""]
    (OUT/"RESEARCH_ANALYSIS.md").write_text("\n".join(lines))
    ids={x["id"] for x in c}
    assert len(ids)==len(c)
    assert all(x["from"] in ids and x["to"] in ids for x in edges)
    assert len(figures)==4
    print(json.dumps({"source_files_verified":len(verified),"components":len(c),"connections":len(edges),
                      "figure_plan":len(figures),"style_selection":"pending","render_attempted":False},ensure_ascii=False))


if __name__=="__main__":
    main()
