"""Render the research narrative and verified results; emit Happy Figure prompts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(OUT / ".mplconfig")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Patch
from PIL import Image, ImageOps
import numpy as np

from collect_evidence import collect

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT_PATH)
FONT = font_manager.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "axes.unicode_minus": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "font.size": 11, "axes.edgecolor": "#D8E0E9"})
C = {"ink": "#24354A", "muted": "#6B7B8F", "line": "#D8E0E9", "blue": "#457FB5",
     "blue_bg": "#F0F6FC", "green": "#53977D", "green_bg": "#EDF6F2", "purple": "#8876AF",
     "purple_bg": "#F5F1FA", "orange": "#C78B50", "orange_bg": "#FFF5E9", "gray": "#9BA6B2"}
MODEL_COLORS = {"B": C["gray"], "G": C["blue"], "R": C["purple"], "K": C["orange"]}
BRIEFS = []
LAYOUT_CHECKS = []


def t(ax, x, y, s, size=11, color=None, weight="normal", ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color or C["ink"], fontweight=weight,
                   ha=ha, va=va, linespacing=1.55, **kw)


def box(ax, x, y, w, h, fill="white", edge=None, radius=.13, dashed=False, lw=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                      facecolor=fill, edgecolor=edge or C["line"], linewidth=lw,
                      linestyle=(0, (4, 3)) if dashed else "solid")
    ax.add_patch(p)
    return p


def arrow(ax, start, end, color=None, dashed=False, rad=0, width=1.5):
    p = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=width,
                        color=color or C["muted"], connectionstyle=f"arc3,rad={rad}",
                        linestyle=(0, (4, 3)) if dashed else "solid", shrinkA=2, shrinkB=2)
    ax.add_patch(p)


def chip(ax, x, y, w, s, color="blue", h=.40, size=10):
    box(ax, x, y, w, h, C.get(color + "_bg", "#F4F6F8"), C.get(color, C["line"]), radius=.08, lw=.7)
    t(ax, x+w/2, y+h/2, s, size, C.get(color, C["ink"]), ha="center")


def panel(ax, x, y, w, h, title, fill="white", color=None, size=14, dashed=False):
    box(ax, x, y, w, h, fill, color, dashed=dashed)
    t(ax, x+.25, y+h-.35, title, size, weight="bold")


def scene(ax, x, y, w, h, phase=0, mode="none", wrist=False, ghost=False):
    """Explicitly schematic robot/geometry frame, never an experimental image."""
    edge = C["line"] if ghost else "#B8C9D8"
    box(ax, x, y, w, h, "#F9FBFD" if not wrist else "#F1F5F9", edge, radius=min(.07, w*.10),
        dashed=ghost, lw=.65)
    if ghost:
        return
    ox, oy = .40, .42
    if mode == "shift":
        ox, oy = .66, .48
        ax.add_patch(Circle((x+w*.40, y+h*.42), w*.065, fill=False, edgecolor=C["orange"],
                            linestyle="--", linewidth=.8))
    if mode == "swap":
        ox, oy = .70, .38
    ax.add_patch(Rectangle((x+w*.67, y+h*.64), w*.22, h*.18, linewidth=.65,
                           facecolor="#E7EEF4", edgecolor="#A4B5C5"))
    ax.add_patch(Circle((x+w*ox, y+h*oy), min(w*.072, h*.12), color=C["orange"], alpha=.85))
    ax.add_patch(Rectangle((x+w*(.32 if mode == "swap" else .68), y+h*.30), w*.085, h*.13,
                           facecolor=C["purple"], edgecolor="none", alpha=.75))
    ex, ey = .25+.35*phase, .32+.20*phase
    points = [(x+w*.08, y+h*.83), (x+w*.27, y+h*.68), (x+w*ex, y+h*ey)]
    ax.plot(*zip(*points), color="#71879B", linewidth=max(.65, w*1.7), solid_capstyle="round")
    for px, py in points[1:]:
        ax.add_patch(Circle((px, py), min(w*.018, .035), color="white", ec="#71879B", lw=.6))
    dx = w*.04
    ax.plot([points[-1][0]-dx, points[-1][0]+dx], [points[-1][1]]*2, color=C["ink"], lw=.7)


def pair(ax, x, y, w, h, phase=0, ghost=False):
    scene(ax, x, y+h*.53, w, h*.47, phase, ghost=ghost)
    scene(ax, x, y, w, h*.47, phase, wrist=True, ghost=ghost)


def action_strip(ax, x, y, w, n=25, h=.17, color="green"):
    for i in range(n):
        ax.add_patch(Rectangle((x+i*w/n, y), w/n*.81, h, color=C[color], alpha=.32+.37*(i % 5)/4, lw=0))


def page(number, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0,16), ylim=(0,9), aspect="equal")
    ax.set_axis_off()
    t(ax, .6, 8.68, f"ICL–π0.5  /  {number:02d}", 10, C["blue"], weight="bold")
    t(ax, .6, 8.21, title, 23, weight="bold")
    t(ax, .6, 7.80, subtitle, 10.5, C["muted"])
    ax.plot([.6,15.4],[7.57,7.57], color=C["line"], lw=.8)
    return fig, ax


def footer(ax, s):
    t(ax, .6, .25, s, 8.7, C["muted"])


def figure_background():
    fig, ax = page(1, "研究背景与问题｜让机器人从示范中适应当前场景",
                   "研究目标：在推理时使用允许的支持示范，提升留出任务、物体与布局条件下的闭环操作表现。")
    panel(ax, .6, 2.05, 4.65, 5.23, "示范条件上下文学习", C["blue_bg"])
    t(ax, .9, 6.40, "任务支持示范", 11, C["blue"], weight="bold")
    for i in range(5):
        pair(ax, .95+i*.79, 5.32, .62, .82, i/4)
    t(ax, .93, 4.98, "示范图像、状态与动作", 10, C["muted"])
    scene(ax, .95, 3.12, 1.7, 1.22, .4)
    t(ax, 1.8, 2.80, "当前观测与指令", 10, ha="center")
    box(ax, 3.04, 3.30, 1.77, .90, "white", C["blue"])
    t(ax, 3.925, 3.75, "π0.5策略", 13, C["blue"], ha="center", weight="bold")
    arrow(ax, (2.70,3.72), (3.02,3.72))
    arrow(ax, (3.92,5.10), (3.92,4.24), C["blue"])
    arrow(ax, (3.92,3.26), (3.92,2.80), C["blue"])
    t(ax, 3.92, 2.55, "闭环动作", 10, ha="center")

    panel(ax, 5.52, 2.05, 4.58, 5.23, "泛化要求：跟随当前布局", C["green_bg"])
    for i,(label,mode) in enumerate((("原布局","none"),("位移10cm","shift"),("物体交换","swap"))):
        x=5.82+i*1.35
        scene(ax,x,4.90,1.18,1.18,.4,mode)
        t(ax,x+.59,4.56,label,10,ha="center")
    t(ax, 5.88, 3.82, "支持示范固定，执行场景改变", 12, weight="bold")
    t(ax, 5.88, 3.19, "任务意图需要保留\n动作需要依据当前观测调整", 11, C["muted"])
    chip(ax, 5.88, 2.38, 3.84, "布局与机械臂均为示意", "green", size=9)

    panel(ax, 10.37, 2.05, 5.03, 5.23, "当前瓶颈：相关片段是否够用？", C["purple_bg"], size=13)
    t(ax, 10.70, 6.42, "全局示范 G：保留整条轨迹覆盖", 11, C["blue"], weight="bold")
    for i in range(8):
        pair(ax, 10.72+i*.53, 5.51, .43, .62, i/7)
    t(ax, 10.70, 5.17, "8个时刻画面 ＋ 128步状态/动作", 9.8, C["muted"])
    t(ax, 10.70, 4.58, "阶段检索 K：三个局部片段", 11, C["orange"], weight="bold")
    for i in range(3):
        x=10.72+i*1.43
        pair(ax,x,3.56,.49,.67,.2)
        action_strip(ax,x+.58,3.78,.65,n=10,h=.17)
    t(ax, 10.70, 3.14, "每段：起始双相机图、状态、25步动作", 9.5, C["muted"])
    box(ax,10.70,2.32,4.32,.47,"white",C["orange"],dashed=True)
    t(ax,12.86,2.56,"过程画面缺失是待验证假设",10,C["orange"],ha="center")
    box(ax,.6,.70,14.8,.94,C["orange_bg"],C["orange"])
    t(ax,8,1.17,"核心问题：阶段检索之后，策略是否还缺少示范过程的视觉信息？",15,weight="bold",ha="center")
    footer(ax,"证据范围：前轮原布局与位移测试中 G 高于 K；这不证明过程画面是唯一原因，也不代表任意新任务的结论。")
    return fig


def figure_motivation():
    fig,ax=page(2,"研究动机｜把“检索相关性”与“视觉过程信息”分开检验",
                "已有动作序列保留时序信息；本轮假设针对策略看到的示范图像，而不是宣称模型完全没有动态信息。")
    panel(ax,.6,4.42,7.23,2.85,"全局示范：整轨迹的视觉覆盖",C["blue_bg"])
    for i in range(8):
        pair(ax,1.0+i*.80,5.37,.59,.88,i/7)
    t(ax,.98,5.06,"8个时刻，来自一条允许的本任务示范",10,C["muted"])
    action_strip(ax,1.0,4.72,6.42,n=32,color="blue")
    panel(ax,8.10,4.42,7.30,2.85,"当前微示范：起始画面 ＋ 动作片段",C["orange_bg"])
    for i in range(5):
        pair(ax,8.55+i*1.25,5.37,.91,.88,.15,ghost=i!=0)
    t(ax,8.55,5.06,"起始双相机图像",10,C["orange"])
    t(ax,11.1,5.06,"过程画面未提供",10,C["muted"])
    action_strip(ax,8.55,4.72,6.0,n=25)
    t(ax,8,3.93,"相关片段已经被选中 ≠ 策略已经看见片段内的视觉变化",15,ha="center",weight="bold")
    for x in (4.2,11.7):
        arrow(ax,(x,4.38),(8 if x<8 else 8.4,4.0),C["muted"],dashed=True)

    panel(ax,.6,.85,4.78,2.55,"动机一：补足局部视觉过程",C["blue_bg"],size=13)
    for i in range(3):
        pair(ax,1.06+i*1.30,1.79,.83,.66,i/2)
    t(ax,.94,1.31,"起始、中间、末端的对应观测",10,C["muted"])
    panel(ax,5.61,.85,4.78,2.55,"动机二：分离内容与图片数量",C["purple_bg"],size=13)
    t(ax,5.94,2.46,"REP3：起始画面重复三次",10,C["purple"])
    t(ax,5.94,1.98,"VID3：三个真实时间位置",10,C["blue"])
    chip(ax,5.94,1.14,4.12,"核心对照：VID3 对 REP3","purple",size=10)
    panel(ax,10.62,.85,4.78,2.55,"动机三：检查收益与计算成本",C["green_bg"],size=13)
    t(ax,10.95,2.41,"F1 → VID3：整体多帧收益？",11)
    t(ax,10.95,1.91,"VID3 → VID8：更密集是否有用？",10.5)
    t(ax,10.95,1.32,"VID8增加计算量，属于探索性比较",9.6,C["muted"])
    footer(ax,"假设边界：G/K 还在全局覆盖、状态/动作长度和表示上不同；即使多帧有效，也不能把原差距全部归因于图像帧数。")
    return fig


def figure_method():
    fig,ax=page(3,"方法｜固定阶段检索，只改变支持图像的时间覆盖",
                "上层为现有检索与控制流程；下层为待验证的 F1 / REP3 / VID3 / VID8 输入对照。")
    top_y=5.80
    specs=[(.6,2.32,"当前查询","双相机观测\n任务/子任务、状态", "blue"),
           (3.25,2.16,"冻结检索编码器","查询向量\n候选只编码起始信息", "blue"),
           (5.75,2.55,"同阶段过滤与排序","允许的示范片段库\n余弦相似度前三段", "purple"),
           (8.65,3.05,"微示范图像与压缩","三段 × 双相机\n图像、状态、动作分别压缩", "orange"),
           (12.05,3.35,"π0.5连续流匹配","128个示范令牌\n预测50步，执行前5步", "green")]
    for x,w,title,body,col in specs:
        panel(ax,x,top_y,w,1.40,title,C[col+"_bg"],size=11.5)
        t(ax,x+.16,6.30,body,9.3,C["muted"])
    for a,b in zip(specs[:-1],specs[1:]):
        arrow(ax,(a[0]+a[1]+.03,6.51),(b[0]-.03,6.51))
    ax.plot([1.76,1.76,13.72],[7.22,7.40,7.40],color=C["green"],lw=1.0)
    arrow(ax,(13.72,7.40),(13.72,7.22),C["green"],width=1.0)
    t(ax,8.05,7.48,"当前观测直接输入策略",8.2,C["green"],ha="center")
    chip(ax,5.80,5.25,2.43,"模拟器辅助阶段","purple",h=.38,size=9.4)
    arrow(ax,(7.02,5.66),(7.02,5.78),C["purple"])
    t(ax,12.13,5.39,"执行动作后更新当前观测",9.3,C["green"])
    arrow(ax,(13.62,5.76),(13.62,5.00),C["green"])
    ax.plot([13.62,1.76],[5.05,5.05],color=C["green"],lw=.9,linestyle=(0,(4,3)))
    arrow(ax,(1.76,5.05),(1.76,5.78),C["green"],dashed=True,width=.9)
    t(ax,13.62,4.78,"每5步重检索与重规划",10,C["green"],ha="center")

    panel(ax,.6,.85,9.44,4.10,"待验证：只改每段每相机的图像时间维",C["blue_bg"],size=13)
    rows=[("F1",[0],[0],"blue"),("REP3",[0,12,24],[0,0,0],"purple"),
          ("VID3",[0,12,24],[0,.5,1],"orange"),
          ("VID8",[0,3,7,10,14,17,21,24],[p/24 for p in [0,3,7,10,14,17,21,24]],"green")]
    for i,(name,offsets,phases,col) in enumerate(rows):
        yy=3.84-i*.78
        t(ax,.94,yy+.20,name,11.3,C[col],weight="bold")
        ax.plot([2.08,8.84],[yy+.20]*2,color=C["line"],lw=.7,zorder=0)
        for off,ph in zip(offsets,phases):
            pair(ax,2.10+off/24*6.32,yy-.02,.39,.46,float(ph))
        t(ax,9.58,yy+.20,str(len(offsets))+"帧",9.3,C[col],ha="right")
    t(ax,.94,1.05,"REP3与VID3名义时间槽均为 0、12、24；仅图像内容不同。",9.2,C["muted"])

    panel(ax,10.35,.85,5.05,3.63,"受控条件与科学边界",C["green_bg"],size=13)
    t(ax,10.67,3.67,"训练同查询、同检索ID、同目标动作",10.5)
    t(ax,10.67,3.15,"每段仍为一个起始状态、25步动作",10.3)
    t(ax,10.67,2.63,"两路图像各32 ＋ 状态32 ＋ 动作32",10.0)
    t(ax,10.67,2.11,"新增画面只进入策略，不进入检索器",10.3,C["orange"])
    t(ax,10.67,1.50,"各变体分别训练；闭环检索ID可不同",9.9,C["muted"])
    footer(ax,"主过滤为阶段类型而非同任务；只读取允许支持示范中的后续观测。末端偏移24不自动表示25步全部执行后的状态。画面为示意。")
    return fig


def figure_results(e):
    fig,ax=page(4,"实验结果｜阶段检索尚未超过全局示范，多帧假设待验证",
                "前轮固定协议：四个留出任务、训练种子42/43、最终19999步、模拟器辅助阶段；B无示范，G/R/K使用L1。")
    labels={"none":"原布局", "shift5":"位移5cm", "shift10":"位移10cm", "swap":"物体交换（O1/O2）"}
    for j,p in enumerate(("none","shift5","shift10","swap")):
        a=fig.add_axes([.055+j*.239,.457,.206,.294])
        for i,m in enumerate("BGRK"):
            for seed,dx,hatch in ((42,-.19,""),(43,.19,"///")):
                r=e["main"][f"{m}_s{seed}_{p}"]
                a.bar(i+dx,r["pct"],.34,color=MODEL_COLORS[m],edgecolor="white" if not hatch else "#52677C",
                      linewidth=.45,hatch=hatch,zorder=3)
                a.text(i+dx,r["pct"]+2.3,f"{r['success']}/{r['n']}",rotation=90,ha="center",va="bottom",fontsize=8.0,color=C["ink"])
        a.set(ylim=(0,100),xlim=(-.6,3.6),xticks=range(4),xticklabels=["B","G","R","K"],yticks=[0,20,40,60,80,100])
        a.set_title(labels[p],fontsize=12,pad=12,color=C["ink"],fontweight="bold")
        a.tick_params(labelsize=9,colors=C["muted"],length=0,pad=5)
        a.spines[["top","right","left"]].set_visible(False)
        a.grid(axis="y",color="#E8EDF2",lw=.7,zorder=0)
        if j==0:
            a.set_ylabel("成功率（%）",fontsize=10,color=C["muted"])
        else:
            a.set_yticklabels([])
    t(ax,.89,7.28,"B 无示范    G 全局示范    R 同阶段随机    K 同阶段相似度",9.8,C["muted"])
    for x,seed,hatch in ((12.43,42,""),(13.77,43,"///")):
        ax.add_patch(Rectangle((x,7.10),.25,.21,facecolor="#C3CFDA",edgecolor="#52677C",lw=.6,hatch=hatch))
        t(ax,x+.35,7.205,f"种子{seed}",9.5,C["muted"])
    t(ax,.65,3.81,"交换测试：B/R 的成功全部来自 O2；O1 四方法双种子均为 0/50。不能据合计声称交换泛化已解决。",10,C["orange"])

    panel(ax,.6,.85,7.15,2.55,"历史CF*干预：正确／换动作／换图像",C["blue_bg"],size=11.8)
    a=fig.add_axes([.180,.143,.260,.184])
    h=e["historical_cfstar_intervention_seed42"]
    keys=["correct","replace_actions","replace_images"]
    a.barh([2,1,0],[h[k]["pct"] for k in keys],color=[C["blue"],C["orange"],C["purple"]],height=.53)
    for yy,k in zip([2,1,0],keys):
        r=h[k]
        a.text(r["pct"]+2,yy,f"{r['success']}/{r['n']}",va="center",fontsize=9,color=C["ink"])
    a.set(yticks=[2,1,0],yticklabels=["正确示范","仅替换示范动作","仅替换示范图像"],xlim=(0,92),xticks=[])
    a.tick_params(axis="y",length=0,pad=6,labelsize=9)
    a.spines[:].set_visible(False)
    t(ax,.93,1.06,"独立历史实验，种子42；替换可能引入分布变化，不能单独证明机制。",8.3,C["muted"])

    panel(ax,8.03,.85,7.37,2.55,"新多帧实验：尚无可报告的评测产物",C["purple_bg"],size=12,dashed=True)
    for i,(name,col) in enumerate((("F1","blue"),("REP3","purple"),("VID3","orange"),("VID8","green"))):
        chip(ax,8.38+i*1.68,2.24,1.42,name,col,h=.43,size=11)
    t(ax,8.38,1.82,"VID3 对 REP3：新的时间内容能否带来收益？",10.6,weight="bold")
    t(ax,8.38,1.32,"保留待验证状态；不以历史K替代新F1，不填预测分数。",9.3,C["muted"])
    footer(ax,"柱高与计数均直接读取逐回合JSON；显示两个种子的观察值，不将其当作任意任务总体估计。历史CF*与本轮PSR不混合比较。")
    return fig


PROMPT_BODIES = [
    """绘制一张中文科研背景与问题图，横向16:9。左区表达推理时的示范条件ICL：支持示范的图像、状态与动作，经上下文编码提供给π0.5；当前观测与指令直接输入策略，输出闭环动作。中区用同一机械臂和几何物体的示意画面，对照原布局、位移10cm、物体交换；不冒充真实评测帧，也不增加新物体类别。右区对照G与K的输入：G是一条允许的本任务完整示范，均匀8个图像时刻、128步状态/动作；K是同阶段库的相似度前三个微示范，每段只有起始双相机图、一个起始状态、25步动作。G不经过阶段相似度检索，K不硬性限制同任务。下方以问号框提出核心问题：阶段检索之后，策略是否还缺少示范过程的视觉信息。已观测G/K性能关系限于前轮既定条件，不画成已证明的因果关系。保持图像、状态、动作三类输入可辨。""",
    """绘制一张中文研究动机图，横向16:9，上方双流对照、下方三个研究动机。左上完整示范用8个时间位置表示全局视觉覆盖；右上局部微示范只提供起始双相机图，中后段图像位置用空框。两侧都保留动作条带，明确动作序列并未丢失时序。中间用虚线问号表达“检索相关性”和“策略看见过程”是不同问题。下方三卡片依次解释：补足起始/中间/末端视觉观测；用REP3对VID3分离新增内容与图片数量；用F1/VID3/VID8检查总体方案、时间覆盖与计算成本。REP3的三张起点图相同，但名义时间槽与VID3均为0、12、24。VID8无REP8对照，不能独自归因为时间信息。不得将增加过程画面画成已获提升；G/K还存在其他输入差异。""",
    """绘制一张中文方法与受控实验图，横向16:9。上方路径为当前双相机图像、任务/子任务文本、状态文本→冻结检索编码器→同阶段过滤与余弦相似度前三段→三微示范的图像/状态/动作压缩→π0.5连续流匹配策略→50步动作块，执行前5步并重检索。示范片段库输入过滤器，模拟器辅助阶段只约束候选阶段；检索编码器对候选只看起始信息，新增中后帧不进入检索器。当前观测也直接输入动作策略。下方四行在统一0至24尺度展示F1偏移[0]、REP3实际源[0,0,0]但名义槽[0,12,24]、VID3源[0,12,24]、VID8源[0,3,7,10,14,17,21,24]；每个时间位置均有顶部与腕部两路画面。各变体分别训练，每段始终一状态与25步动作，三个检索槽不变，图像各压缩32令牌、状态32、动作32，总128。固定训练查询的检索ID一致，闭环分叉后ID可不同。只允许读取完整提供的支持示范后续画面，不能读取当前执行未来观测；偏移24不是自动执行完25步之后。多帧部分使用虚线标成待验证设计。""",
    """绘制中文实验结果版式图，保持随附真实结果SVG的数值、分母、坐标、方法与种子对应关系。上方四小面板分别为原布局、位移5cm、位移10cm、物体交换；每个面板按B/G/R/K排列，两个训练种子分别用实心与斜线区分。前三条件每种子200次，交换每种子100次且仅O1/O2。B无示范，G全局示范，R同阶段随机，K同阶段相似度；均为最终19999步、评测seed7、模拟器辅助阶段。B/R交换成功全部来自O2，O1各模型各种子均零，必须保留这个边界。左下展示独立历史CF*种子42的正确示范138/200、仅换示范动作4/200、仅换示范图像129/200，不与PSR混作同一训练协议。右下F1/REP3/VID3/VID8仅标未发现评测产物，不填零分、预测分数或虚构趋势。任何图像模型输出只能用作版式参考，真实数据层以随附脚本生成的SVG为准，不允许生成或改写实证证据。""",
]


def labels_for(fig):
    labels=[]
    for ax in fig.axes:
        labels += [a.get_text() for a in ax.texts if a.get_visible()]
        if ax.axison:
            labels += [ax.get_title(),ax.get_xlabel(),ax.get_ylabel()]
            labels += [v.get_text() for v in ax.get_xticklabels()+ax.get_yticklabels() if v.get_visible()]
    return list(dict.fromkeys(s for s in labels if s.strip()))


def save(fig, name, description, i):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    limits=fig.bbox
    outside=[]
    for ax in fig.axes:
        for text in ax.texts:
            if not text.get_visible() or not text.get_text():
                continue
            bb=text.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > limits.width+1 or bb.y1 > limits.height+1:
                outside.append(text.get_text())
    if outside:
        raise ValueError(f"Text outside canvas in {name}: {outside}")
    for ext in ("png","svg","pdf"):
        fig.savefig(OUT/f"{name}.{ext}",dpi=200,facecolor="white",metadata={"Creator":"ICL-pi05 research figure build"})
    BRIEFS.append({"name":name,"description":description,"labels":labels_for(fig),"prompt_body":PROMPT_BODIES[i]})
    LAYOUT_CHECKS.append({"figure":name,"text_outside_canvas":outside,"size_px":[3200,1800]})
    plt.close(fig)


def write_prompts(e):
    text=["# ICL–π0.5 中文科研绘图提示词（四部分）", "",
          "按 [happy-figure-skill](/root/.codex/skills/happy-figure-skill/SKILL.md) 的领域母版、图类型、语言及质检规则整理。", "",
          "## 文档理解", "",
          "- 研究主题：机器人操作中的示范条件上下文学习，以 π0.5 连续流匹配策略为基础。",
          "- 交付范围：研究背景和问题、研究动机、方法、实验结果，分别形成四张图与四组独立提示词。",
          "- 科学主线：前轮阶段检索未超过全局示范，进一步检验支持示范中的过程画面是否有益。",
          "- 内容社区：NeurIPS/ICML/ICLR 的多模态学习与机器人研究；概念图采用精修科研图形摘要，结果图采用清晰克制的定量版式。",
          "- 语言与模型：中文提示词和中文标签，保留方法名与数字；适用于具备中文文字渲染能力的绘图模型。", "",
          "## 选用依据", "",
          "[本轮任务书](../GOAL.md)规定 F1/REP3/VID3/VID8 的受控设计；[前轮任务书](../../pi05_stage_retrieval/GOAL.md)及实际模型、策略、排序代码说明 G/K 的输入和检索方式。实验数值从原始逐回合JSON重算，见 [numbers.json](numbers.json) 与 [来源哈希清单](source_manifest.json)。历史 CF* 图像/动作替换是独立实验，不与阶段检索混合统计。", "",
          "四张已生成图见 [REPORT.md](REPORT.md)。以下每个代码块均为可独立复制的完整提示词；可见文字清单已内嵌。", ""]
    for i,b in enumerate(BRIEFS,1):
        text += [f"## {i}．{b['description']}", "", "```text",
                 "采用机器学习论文的信息结构：白底、清楚的数据流、低饱和蓝/绿/紫/橙、细边框、中文无衬线字体。概念图可用克制的柔和层次，结果图避免装饰干扰。所有机器人和画面均为示意，不冒充真实实验照片。",
                 b["prompt_body"], ""]
        if i==4:
            text += ["以下是直接从原始逐回合结果重算的成功次数，顺序为种子42、种子43："]
            for p,label in (("none","原布局"),("shift5","位移5cm"),("shift10","位移10cm"),("swap","物体交换")):
                cells=[]
                for m in "BGRK":
                    a,c=(e["main"][f"{m}_s{s}_{p}"] for s in (42,43))
                    cells.append(f"{m}：{a['success']}/{a['n']}、{c['success']}/{c['n']}")
                text.append(label+"；"+"；".join(cells)+"。")
            text.append("")
        text += ["图中所有可见文字只能使用以下内容："]
        for j,label in enumerate(b["labels"],1):
            text.append(f"{j}. {json.dumps(label,ensure_ascii=False)}")
        text += ["不要生成清单之外的标题、图例、说明段、脚注、随机文字、坐标文字或结构字段。列表编号不显示在图中。不要新增统计显著性、训练曲线或未测量的性能数据。图形箭头不能把假设变成确定因果，也不能把实验计划变成结果。",
                 "```", ""]
    text += ["生成后请审查科学结构、箭头、文字、数值及数据边界；定量结果以源JSON和标准绘图脚本生成的图为准。", ""]
    (OUT/"HAPPY_PROMPTS.md").write_text("\n".join(text))


def write_report(e):
    sections=[
        ("01_background_problem","研究背景和问题","研究目标是推理时通过支持示范适应留出任务与场景变化。前轮 G 使用整轨迹覆盖，K 使用同阶段检索片段；两者并非只在图像帧数上不同。"),
        ("02_motivation","研究动机","把检索相关性与策略看到的视觉过程分开。关键对照是 VID3 对 REP3：图片数、名义时间槽与计算结构一致，只改变中间/末端图片内容。"),
        ("03_method","方法","上方展示已实现的阶段检索框架，下方展示尚待验证的多帧输入设计。所有新增画面来自允许的支持示范；当前执行回合的未来观测不能用于检索或策略输入。"),
        ("04_results","实验结果","主结果从原始评测 JSON 重算，逐项检查任务、初始化、模型、最终检查点、支持回合、阶段条件、布局协议与扰动有效性。四方法、两个种子、四扰动共 5,600 次主评测；历史 CF* 干预为独立实验。"),
    ]
    out=["# ICL–π0.5 科研绘图：背景、动机、方法与实验结果", "",
         "中文四图已生成，每张同时提供 PNG、SVG 和 PDF；科研绘图提示词按 happy skill 整理在 [HAPPY_PROMPTS.md](HAPPY_PROMPTS.md)。", "",
         "概念图用标准绘图工具渲染，可作为当前研究的讲解稿；机械臂、物体和相机画面为示意。结果图直接读取真实逐回合数据。没有调用外部图像生成服务，也没有把新实验的预期收益画成结果。", "",
         "![四图总览](00_overview.png)", ""]
    for stem,title,body in sections:
        out += [f"## {title}", "", body, "", f"![{title}]({stem}.png)", "",
                f"[PNG]({stem}.png) · [SVG]({stem}.svg) · [PDF]({stem}.pdf)", ""]
    out += ["## 结果数值与解释边界", "",
            "以下均保留两个训练种子；表内每个格子的顺序是 **42 / 43**，为成功数/评测数。", "",
            "| 方法 | 原布局 | 位移5cm | 位移10cm | 物体交换 |", "|---|---|---|---|---|"]
    for m,name in (("B","无示范"),("G","全局示范"),("R","同阶段随机"),("K","同阶段相似度")):
        vals=[]
        for p in ("none","shift5","shift10","swap"):
            a,b=(e["main"][f"{m}_s{s}_{p}"] for s in (42,43))
            vals.append(f"{a['success']}/{a['n']} · {b['success']}/{b['n']}")
        out.append(f"| {m}：{name} | "+" | ".join(vals)+" |")
    out += ["", "G 在本次两个种子的原布局及位移条件均高于 K。K−G 的差异分别是：原布局 −19.5、−5.5 个百分点；位移 10cm 为 −29.5、−1.0 个百分点。不能忽略种子差异，也不能从这两个种子估计任意新任务上的总体收益。", "",
            "交换任务需要拆开看：O1 的四方法双种子均为 0/50；O2 的 B 为 43/50、42/50，R 为 49/50、47/50，G/K 均为 0/50。B/R 的合计成功不能说明已解决跨物体交换泛化，更不能单独归因于检索质量。", "",
            "独立历史 CF* 干预中，正确示范 138/200，仅替换动作 4/200，仅替换图像 129/200。这说明该设置对动作替换更敏感；替换会改变输入分布，不能独自证明模型的因果机制，也不能与 PSR 合并成同一训练条件。", "",
            "本次未发现 F1/REP3/VID3/VID8 的评测产物，只展示其研究设计，不报告新成功率。这是对共享文件系统产物的检查，不是对远端训练进程是否运行的判断。历史 K 不是本轮重训 F1 的结果。", "",
            "阶段来源是模拟器辅助的 oracle_stage；不是自主阶段识别成绩。图中的片段末帧偏移24指对应的可用观测，不自动表示执行完25步之后的结果。", "",
            "## 科学内容与实现对应", "",
            "| 内容 | 当前状态 | 证据 |", "|---|---|---|",
            "| 同阶段检索、相似度前三段、每5步重规划 | 已有实现与评测 | 前轮代码、冻结计划、原始主评测 |",
            "| G为本任务固定完整支持示范 | 已有实现与评测 | 每个G结果的 g_episode 与允许支持回合 |",
            "| K候选主过滤为阶段类型，不是任务ID | 已有实现 | 前轮任务书5.3及策略检索代码 |",
            "| 3段×双相机、25步动作、固定128示范令牌 | 已有框架／本轮固定条件 | 模型实现与本轮任务书 |",
            "| REP3/VID3内容对照及VID8探索 | 待验证设计 | 本轮任务书；尚无评测文件 |", "",
            "## 可复现性与来源", "",
            f"生成时间：{e['generated_utc']}。原始评测和原始报告均以只读方式使用。主评测来源为 `pi05_stage_retrieval/outputs/eval/psr_{{b,g,r,k}}_s{{42,43}}_{{L0,L1}}`；历史干预来自 `layout_test/outputs/eval/cf_a2/none` 及 `ctx_index/outputs/eval/cf_a2_dact/none`、`cf_a2_dimg/none`。", "",
            "- [数值、逐任务结果与协议](numbers.json)",
            "- [原始来源 SHA256 清单](source_manifest.json)",
            "- [数据核对明细](checks.json)",
            "- [主评测逐回合表](primary_trials.csv)",
            "- [四图提示词](HAPPY_PROMPTS.md)",
            "- [数据收集脚本](collect_evidence.py)与[绘图脚本](build_figures.py)", "",
            "在项目根目录重新生成：", "", "```bash", "python pi05_micro_video/research_figures/build_figures.py", "```", "",
            "来源文档：[本轮多帧实验任务书](../GOAL.md)、[前轮阶段检索任务书](../../pi05_stage_retrieval/GOAL.md)、[历史上下文索引报告](../../ctx_index/outputs/report/REPORT.md)。", "",
            "生成后已核对全部四部分内容、数值来源和导出文件；用于正式论文前仍需作者审阅研究表述与投稿版式。", ""]
    (OUT/"REPORT.md").write_text("\n".join(out))


def main():
    evidence=collect()
    specifications=[("01_background_problem","研究背景和问题",figure_background),
                    ("02_motivation","研究动机",figure_motivation),
                    ("03_method","方法",figure_method),
                    ("04_results","实验结果",lambda:figure_results(evidence))]
    for i,(name,desc,fn) in enumerate(specifications):
        save(fn(),name,desc,i)
    sheet=Image.new("RGB",(2400,1350),"white")
    for i,(name,_,_) in enumerate(specifications):
        im=Image.open(OUT/f"{name}.png").convert("RGB").resize((1200,675),Image.Resampling.LANCZOS)
        sheet.paste(im,((i%2)*1200,(i//2)*675))
    sheet.save(OUT/"00_overview.png")
    write_prompts(evidence)
    write_report(evidence)
    (OUT/"figure_briefs.json").write_text(json.dumps(BRIEFS,ensure_ascii=False,indent=2)+"\n")
    checks={"generated_utc":datetime.now(timezone.utc).isoformat(),"layout":LAYOUT_CHECKS,"files":{}}
    for name,_,_ in specifications:
        for ext in ("png","svg","pdf"):
            p=OUT/f"{name}.{ext}"
            checks["files"][p.name]={"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    for filename in ("HAPPY_PROMPTS.md","REPORT.md"):
        data=(OUT/filename).read_text()
        for forbidden in ("{VISIBLE_TEXT_RULE}","[Paste the full Visual Schema here]","[Insert extracted research context]","---BEGIN PROMPT---","---END PROMPT---"):
            if forbidden in data:
                raise ValueError(f"unresolved scaffold in {filename}")
    if (OUT/"HAPPY_PROMPTS.md").read_text().count("图中所有可见文字只能使用以下内容") != 4:
        raise ValueError("four independent embedded label rules required")
    (OUT/"render_checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2)+"\n")
    print("Rendered four Chinese figures (PNG/SVG/PDF), contact sheet, four Happy Figure prompts, and evidence report.")


if __name__=="__main__":
    main()
