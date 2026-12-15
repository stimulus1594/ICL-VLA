// Native editable presentation. This is not the codex-ppt AI-image pipeline.
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');
const {applyTheme} = require('/root/.codex/skills/pptx/scripts/apply_theme.js');
const DIR = __dirname;
const ROOT = path.resolve(DIR,'../..');
const OUTLINE = path.join(ROOT,'presentations/ICL_PI05_Defense');
const NUM = JSON.parse(fs.readFileSync(path.join(ROOT,'pi05_micro_video/research_figures/numbers.json'),'utf8'));
const CI = JSON.parse(fs.readFileSync(path.join(OUTLINE,'source_audit.json'),'utf8')).ctx_index_seed42;
const PLAN = JSON.parse(fs.readFileSync(path.join(OUTLINE,'deck_spec.draft.json'),'utf8'));
const pres = new pptxgen();
pres.layout='LAYOUT_WIDE';
pres.author='';
pres.subject='ICL–π0.5 示范索引与时序信息：阶段性研究汇报';
pres.title='面向机器人操作的示范条件上下文学习';
pres.lang='zh-CN';
pres.company='';
const THEME={name:'ICL Scientific Defense',headFontFace:'Microsoft YaHei',bodyFontFace:'Microsoft YaHei',
 colors:{dk1:'152D4B',lt1:'FFFFFF',dk2:'46566D',lt2:'F3F6FA',accent1:'004A9F',accent2:'B5121B',
 accent3:'655C88',accent4:'277868',accent5:'858F9E',accent6:'DCE9F8',hlink:'004A9F',folHlink:'655C88'}};
pres.theme={headFontFace:THEME.headFontFace,bodyFontFace:THEME.bodyFontFace,lang:'zh-CN'};
const C=pres.SchemeColor,S=pres.ShapeType;
const W=13.333333,H=7.5;
const LOG=[], CHARTS=[], NOTES=[], CONTENT=[];
let objectId=0,slideId=0;
const nm=(prefix='obj')=>prefix+'_'+(++objectId);

pres.defineSlideMaster({title:'CONTENT',background:{color:C.background1},margin:0,
 objects:[
  {placeholder:{options:{name:'title',type:'title',x:.65,y:.53,w:12.03,h:.68,fontSize:36,bold:true,color:C.text1,margin:0,align:'left',fontFace:'+mj-lt'},text:''}},
  {placeholder:{options:{name:'kicker',type:'body',x:.67,y:.17,w:11.9,h:.24,fontSize:11,color:C.accent1,margin:0,fontFace:'+mn-lt'},text:''}},
  {placeholder:{options:{name:'source',type:'body',x:.67,y:7.06,w:12.0,h:.22,fontSize:10,color:C.text2,margin:0,fontFace:'+mn-lt'},text:''}}
 ]});
pres.defineSlideMaster({title:'COVER',background:{color:C.background1},margin:0,objects:[
 {placeholder:{options:{name:'source',type:'body',x:.75,y:7.06,w:11.8,h:.22,fontSize:10,color:C.text2,margin:0,fontFace:'+mn-lt'},text:''}}
]});

function txt(sl,text,x,y,w,h,size=20,color=C.text1,bold=false,extra={}){
 const id=nm('text');
 sl.addText(text,{x,y,w,h,fontSize:size,color,bold,margin:0,breakLine:false,valign:'mid',isTextBox:true,objectName:id,...extra});
 LOG.push({slide:slideId,id,type:'text',text,x,y,w,h,fontSize:size});
 return id;
}
function rect(sl,x,y,w,h,fill=C.background2,line=C.background2,round=false,extra={}){
 const id=nm('shape');
 sl.addShape(round?S.roundRect:S.rect,{x,y,w,h,rectRadius:.09,fill:{color:fill},line:{color:line,width:.8},objectName:id,...extra});
 LOG.push({slide:slideId,id,type:'shape',x,y,w,h});
 return id;
}
function node(sl,label,x,y,w,h,fill=C.background2,color=C.text1,size=18){
 rect(sl,x,y,w,h,fill,fill,true);
 txt(sl,label,x+.12,y+.09,w-.24,h-.18,size,color,true,{align:'center'});
}
function line(sl,x1,y1,x2,y2,color=C.text2,end=false,dash='solid',width=1.4){
 sl.addShape(S.line,{x:Math.min(x1,x2),y:Math.min(y1,y2),w:Math.abs(x2-x1),h:Math.abs(y2-y1),flipH:x2<x1,flipV:y2<y1,
  line:{color,width,dashType:dash,beginArrowType:'none',endArrowType:end?'triangle':'none'},objectName:nm('edge')});
}
function arrow(sl,x1,y1,x2,y2,color=C.text2,dash='solid'){line(sl,x1,y1,x2,y2,color,true,dash);}
function section(name){pres.addSection({title:name});}
function slide(title,kicker,source,sectionTitle,cover=false){
 const s=pres.addSlide({masterName:cover?'COVER':'CONTENT',sectionTitle});
 slideId++;
 if(!cover){s.addText(title,{placeholder:'title',isTextBox:true,objectName:'slide_title'});s.addText(kicker,{placeholder:'kicker',isTextBox:true,objectName:'slide_section'});}
 s.addText(source,{placeholder:'source',isTextBox:true,objectName:'source_note'});
 CONTENT.push({slide:slideId,title,section:sectionTitle,source});
 return s;
}
function takeaway(sl,text,y=6.40,color=C.accent1){
 rect(sl,.65,y,12.03,.43,C.background2,C.background2,true);
 txt(sl,text,.86,y+.045,11.61,.34,16,color,true);
}
function bullets(sl,items,x,y,w,size=20,gap=1.15){
 items.forEach((v,i)=>{
  txt(sl,String(i+1).padStart(2,'0'),x,y+i*gap,.45,.32,12,C.accent1,true);
  txt(sl,v,x+.58,y+i*gap-.02,w-.58,.84,size,C.text1,false,{valign:'top'});
 });
}
function metric(sl,value,label,x,y,w=2.8,color=C.accent1){
 txt(sl,value,x,y,w,.70,34,color,true);
 txt(sl,label,x,y+.80,w,.64,16,C.text2);
}
function notes(sl,text){
 sl.addNotes(text);
 NOTES.push({slide:slideId,title:CONTENT[CONTENT.length-1].title,text});
}
function chart(sl,type,data,x,y,w,h,opts={}){
 const base={x,y,w,h,showTitle:false,showLegend:true,showValue:true,legendPos:'b',
  legendFontFace:'+mn-lt',legendFontSize:12,catAxisLabelFontFace:'+mn-lt',catAxisLabelFontSize:14,
  valAxisLabelFontFace:'+mn-lt',valAxisLabelFontSize:12,dataLabelFontFace:'+mn-lt',dataLabelFontSize:12,
  showValAxisTitle:true,valAxisTitle:'成功率（%）',valAxisTitleFontFace:'+mn-lt',valAxisTitleFontSize:12,valAxisTitleColor:THEME.colors.dk2,
  catAxisLabelColor:THEME.colors.dk2,valAxisLabelColor:THEME.colors.dk2,dataLabelColor:THEME.colors.dk1,
  chartColors:[THEME.colors.accent5,THEME.colors.accent1,THEME.colors.accent3,THEME.colors.accent2],
  catGridLine:{style:'none'},valGridLine:{color:'E2E8F0',size:.7},catAxisLineShow:false,valAxisLineShow:false,
  showCatName:false,showSerName:false,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.0',
  valAxisMinVal:0,valAxisMaxVal:100,valAxisMajorUnit:20,showBorder:false,
  showMarker:true,markerSize:6,showLine:true,lineSize:2.2,
  chartArea:{fill:{color:THEME.colors.lt1},border:{color:THEME.colors.lt1,pt:0}},
  plotArea:{fill:{color:THEME.colors.lt1},border:{color:THEME.colors.lt1,pt:0}},
  showShadow:false,lang:'zh-CN',...opts};
 sl.addChart(type,data,{...base,objectName:nm('chart')});
 CHARTS.push({slide:slideId,type,data,options:base});
}
function table(sl,rows,x,y,w,widths,font=17,rowH=.63){
 const data=rows.map((row,i)=>row.map(v=>({text:String(v),options:{fill:i===0?C.accent1:(i%2?C.background1:C.background2),color:i===0?C.background1:C.text1,bold:i===0}})));
 sl.addTable(data,{x,y,w,colW:widths,rowH,fontSize:font,fontFace:'+mn-lt',margin:.13,
  border:{type:'solid',pt:.6,color:'D8DEE8'},color:C.text1,autoPage:false,
  valign:'mid',objectName:nm('table'),isTextBox:true});
 LOG.push({slide:slideId,type:'table',x,y,w,h:rowH*rows.length});
}
function frame(sl,x,y,w,h,phase=0,missing=false){
 rect(sl,x,y,w,h,C.background1,C.accent5,true,{line:{color:C.accent5,width:.65,dashType:missing?'dash':'solid'}});
 if(missing){txt(sl,'?',x,y+.04,w,h-.08,16,C.accent5,false,{align:'center'});return;}
 sl.addShape(S.ellipse,{x:x+w*.47,y:y+h*.52,w:w*.15,h:h*.24,fill:{color:C.accent2},line:{color:C.accent2},objectName:nm('scene_object')});
 rect(sl,x+w*.75,y+h*.2,w*.16,h*.15,C.accent6,C.accent6);
 const endX=x+w*(.28+.35*phase),endY=y+h*(.65-.2*phase);
 line(sl,x+w*.1,y+h*.18,x+w*.32,y+h*.38,C.accent1,false,'solid',1.2);
 line(sl,x+w*.32,y+h*.38,endX,endY,C.accent1,false,'solid',1.2);
}
function pair(sl,x,y,w,h,phase=0,missing=false){frame(sl,x,y,w,h*.46,phase,missing);frame(sl,x,y+h*.54,w,h*.46,phase,missing);}
function actionStrip(sl,x,y,w,n=25){for(let i=0;i<n;i++)rect(sl,x+i*w/n,y,w/n*.77,.09,C.accent4,C.accent4);}

function build(){
 section('研究背景与问题');
 let s=slide('','', 'ICL–π0.5 · 阶段性研究汇报 · 2026.12.13','研究背景与问题',true);
 txt(s,'机器人学习 / 研究汇报',.75,.65,7,.4,17,C.accent1,true);
 txt(s,'面向机器人操作的\n示范条件上下文学习',.75,1.65,9.6,1.65,38,C.text1,true);
 txt(s,'π0.5的示范索引与时序信息研究',.78,3.65,9.7,.64,26,C.accent1,true);
 txt(s,'研究背景与问题  /  动机  /  方法  /  实验结果',.78,4.65,10.5,.50,19,C.text2);
 txt(s,'已有证据与待验证方案分别报告',.78,5.63,9.5,.45,17,C.accent2,true);
 for(let i=0;i<3;i++)pair(s,10.95,1.60+i*1.38,1.33,1.03,i/2);
 notes(s,'各位老师好，我汇报的内容是基于π0.5的示范条件上下文学习。这里关注的不是让策略记住一条支持轨迹，而是让它在推理时从支持示范中提取任务信息，并根据当前场景调整动作。\n\n汇报会先介绍背景和研究问题，再展示全局示范、固定示范内索引和阶段检索的已有证据，最后说明我们准备怎样用受控实验检验视觉时间信息。当前多帧方案仍是待验证设计，我会把它与已经测得的结果明确区分。');

 s=slide('研究主线：用证据约束方法改进','01 研究背景与问题','来源：既有评测与 pi05_micro_video/GOAL.md','研究背景与问题');
 const roadmap=[['研究目标','从示范中适应\n当前场景'],['已有证据','阶段检索尚未\n超过全局示范'],['可检验假设','微示范过程\n画面可能不足'],['受控验证','VID3 对 REP3']];
 roadmap.forEach((v,i)=>{const x=.67+i*3.13;node(s,v[0],x,1.94,2.63,.55,C.accent6,C.accent1,19);txt(s,v[1],x,2.77,2.63,1.05,19,C.text1,true,{align:'center'});if(i<3)arrow(s,x+2.72,2.2,x+3.03,2.2,C.accent1);});
 rect(s,.67,4.35,5.85,1.48,C.background2,C.background2,true);txt(s,'已测得',.95,4.60,2,.35,18,C.accent1,true);txt(s,'G/K差距存在，但大小随训练种子变化',.95,5.08,5.20,.48,20);
 rect(s,6.83,4.35,5.84,1.48,C.background2,C.background2,true);txt(s,'待检验',7.11,4.60,2,.35,18,C.accent2,true);txt(s,'新增时间内容能否带来独立收益？',7.11,5.08,5.20,.48,20);
 notes(s,'这项研究的主线可以分成四步。首先，我们想让支持示范帮助策略适应当前执行场景。接着看已有证据：在本次阶段检索实验中，全局示范G的表现高于K，但两个训练种子的差距不同。\n\n这使我们提出一个具体假设：检索阶段本身已经受到控制，策略仍可能缺少片段过程的视觉信息。要检验它，不能直接增加图片后就把任何提升称为时间信息收益，而需要REP3这一重复图片对照。接下来每一部分都会沿着这条证据链展开。');

 s=slide('研究背景：支持示范与执行场景不同','01 研究背景与问题','示意画面；评测条件为原布局、位移及物体交换','研究背景与问题');
 const scene=path.join(OUTLINE,'assets/figures/background_scene.png');
 s.addImage({path:scene,x:.9,y:1.60,w:4.3,h:4.8375,altText:'示意图：支持示范固定，执行场景出现位移或物体交换',objectName:'layout_change_schematic'});
 bullets(s,['支持示范提供任务过程、状态与动作信息','当前观测决定目标位置和执行反馈','策略需要迁移任务意图，并调整具体动作'],5.70,2.05,6.2,22,1.25);
 takeaway(s,'本报告只讨论LIBERO既定留出条件，不直接外推到任意真实机器人任务');
 notes(s,'先看左边的场景示意。支持示范保持不变，而执行时目标物体可能发生位置变化，也可能与其他物体交换位置。这时，直接重放支持动作通常不足以完成任务。\n\n示范应当提供的是任务过程和操作关系，当前观测提供的是此刻目标在哪里、动作执行后发生了什么。因此，研究中的关键问题是：策略是否真正结合了这两类信息。这里的图是布局示意，不是真实实验帧；结论也只限定在当前LIBERO留出任务及扰动协议。');

 s=slide('研究定位：三种示范组织方式','01 研究背景与问题','来源：ContextFlow实现、ctx_index任务书、ICI-VLA复现任务书','研究背景与问题');
 table(s,[['组织方式','上下文单位','本项目中的角色'],['全局示范','一条完整支持轨迹','提供完整过程与全局覆盖'],['固定示范内索引','均匀／关键帧／局部窗口','检查从同一条示范选择哪些位置'],['阶段检索','允许库中的三个微示范','根据当前阶段与相似度选择片段']],.67,1.95,12.0,[2.55,4.05,5.4],18,.78);
 txt(s,'继承检索思想，保留π0.5连续流匹配动作头',.92,5.65,11.5,.55,24,C.accent1,true);
 notes(s,'这三种方式需要区分开。全局示范使用一条完整支持轨迹的采样结果；ctx_index是在这条固定示范内部改变选帧和局部窗口；阶段检索则从允许的片段库中动态选择微示范。\n\nICI-VLA给我们的启发是把示范分解成可检索的局部参考，但本项目没有直接照搬离散动作预测，而是保留π0.5的连续流匹配动作头。后面出现的ctx_index关键帧方案和PSR的K检索不是同一个算法，不能因为都曾使用字母K就混在一起解释。');

 section('研究动机与方法');
 s=slide('研究问题：检索相关片段是否足够？','02 研究动机与方法','来源：阶段检索实际输入与本轮受控实验设计','研究动机与方法');
 const qs=[['检索相关性','候选是否符合当前阶段与任务需求？'],['内容充分性','起始画面能否表达片段内状态变化？'],['策略适应性','是否结合当前场景，而非依赖支持轨迹？']];
 qs.forEach((v,i)=>{node(s,v[0],.75,1.88+i*1.19,2.35,.66,C.accent6,C.accent1,19);txt(s,v[1],3.43,1.86+i*1.19,8.8,.76,22);});
 takeaway(s,'本轮只改变策略看到的支持图像时间维，检索规则与动作长度保持不变',6.20,C.accent2);
 notes(s,'把问题分成三层会更清楚。第一层是检索相关性，第二层是被检索内容是否足够，第三层是策略究竟怎样使用这些内容。即使第一层做得合理，也不能直接保证后两层得到解决。\n\n我们选择先控制阶段和检索器，固定支持片段，再检查策略看到的图像时间覆盖。这样，主实验的结论会更明确：如果VID3超过同结构的REP3，就支持新增图像内容有益；如果没有超过，也能约束当前输入组织和固定令牌预算下的方案。');

 s=slide('策略骨架：多模态示范前缀与连续动作','02 研究动机与方法','来源：ContextFlow.embed_micro_demo / prefix / sample_actions','研究动机与方法');
 rect(s,.68,1.78,3.12,3.65,C.background2,C.background2,true);txt(s,'三段微示范输入',.92,1.99,2.60,.36,20,C.accent1,true);
 node(s,'双相机图像 → 64令牌',.91,2.65,2.65,.56,C.background1,C.text1,16);
 node(s,'起始状态 → 32令牌',.91,3.48,2.65,.56,C.background1,C.text1,16);
 node(s,'片段动作 → 32令牌',.91,4.31,2.65,.56,C.background1,C.text1,16);
 arrow(s,3.86,3.30,4.27,3.30,C.accent1);
 node(s,'128个\n示范令牌',4.33,2.78,1.85,1.10,C.accent6,C.accent1,19);
 node(s,'上下文\n专家',6.67,2.52,1.95,1.20,C.accent6,C.accent1,21);arrow(s,6.23,3.30,6.63,3.13,C.accent1);
 node(s,'连续流匹配\n动作专家',9.08,2.52,3.04,1.20,C.accent6,C.accent1,21);arrow(s,8.67,3.13,9.04,3.13,C.accent1);
 node(s,'当前图像与\n任务／子任务',4.33,4.60,2.53,.93,C.background2,C.text1,17);
 line(s,6.9,5.06,7.65,5.06,C.text2);arrow(s,7.65,5.06,7.65,3.76,C.text2);
 node(s,'当前连续状态',8.13,4.60,2.18,.93,C.background2,C.text1,16);arrow(s,9.15,4.56,10.05,3.77,C.text2);
 node(s,'50步动作块\n执行前5步',10.77,4.60,1.80,.93,C.background2,C.text1,16);arrow(s,11.66,3.76,11.66,4.56,C.accent1);
 takeaway(s,'示范块不读取当前块；当前信息直接进入策略。固定128个示范令牌');
 notes(s,'这一页展示已经实现的策略骨架。支持图像、起始状态和动作分别压缩：两路图像各32个令牌，状态32个，动作32个，总共128个。它们作为示范前缀进入上下文专家。\n\n当前图像和任务、子任务文本也直接进入上下文前缀，当前连续状态则进入动作专家。动作专家保留连续流匹配形式，输出50步动作块，每次只执行前5步。注意，示范块不能读取当前观测块，这使支持信息可以缓存；当前块可以读取示范。示范图像分支stop_gradient不等于整个SigLIP冻结。');

 s=slide('前序发现：固定示范内选帧未带来稳定收益','02 研究动机与方法','来源：ctx_index种子42原始结果；固定示范内索引，与PSR分别报告','研究动机与方法');
 chart(s,pres.ChartType.bar,[{name:'原布局',labels:Object.keys(CI),values:Object.values(CI).map(x=>x.none.pct)},
  {name:'位移10cm',labels:Object.keys(CI),values:Object.values(CI).map(x=>x.shift10.pct)}],.72,1.85,8.30,4.50,{barDir:'col',grouping:'clustered',chartColors:[THEME.colors.accent1,THEME.colors.accent2],valAxisMaxVal:90});
 metric(s,'69% → 50%','均匀 → 局部窗口\n原布局，单种子42',9.43,2.30,2.85,C.accent2);
 txt(s,'只调整固定示范的选帧位置，尚未证明可改善当前泛化瓶颈',9.43,4.55,2.85,1.2,20,C.text1,true);
 takeaway(s,'关键帧索引（ctx_index）与同阶段相似度检索（PSR）是不同实验');
 notes(s,'这组前序实验只改变一条固定示范中的索引方式。看左侧图，原布局下均匀、关键帧、局部窗口和全局加局部的成功数分别是138、130、100和133，分母都是200。位移10厘米时分别是68、63、44和50。\n\n这一页展示种子42，因此只支持单种子描述，不能把数值方向直接推广为稳定机制。它说明局部化并不会自动提高表现，也促使我们进一步检查被检索片段本身提供了什么信息。这里的关键帧方案不是后面的PSR相似度K检索。');

 s=slide('方法一：同阶段微示范索引库','02 研究动机与方法','来源：library/entries.json；psr/rank.py；PSRPolicy.infer','研究动机与方法');
 s.addShape(S.can,{x:.8,y:2.5,w:2.3,h:2.75,fill:{color:C.accent6},line:{color:C.accent1,width:1.1},objectName:'support_library'});
 txt(s,'允许的\n示范片段库',1.02,3.00,1.86,1.1,24,C.accent1,true,{align:'center'});
 txt(s,'12,765条训练片段',.80,5.46,2.70,.55,17,C.text2);
 node(s,'当前观测／任务／状态',3.65,1.80,3.02,.70,C.background2,C.text1,17);
 node(s,'冻结RD-Encoder',7.18,1.80,3.13,.70,C.accent6,C.accent1,19);arrow(s,6.71,2.15,7.13,2.15,C.accent1);
 node(s,'同阶段过滤',4.00,3.73,2.50,.80,C.accent6,C.accent1,20);arrow(s,3.15,4.15,3.95,4.15,C.accent1);
 node(s,'余弦前三段',7.17,3.73,2.55,.80,C.accent6,C.accent1,20);arrow(s,6.55,4.15,7.12,4.15,C.accent1);
 line(s,8.75,2.55,8.75,3.25,C.accent1);arrow(s,8.75,3.25,8.75,3.68,C.accent1);
 node(s,'3个微示范',10.36,3.73,2.14,.80,C.background2,C.text1,19);arrow(s,9.77,4.15,10.31,4.15,C.accent1);
 node(s,'模拟器辅助阶段',4.0,5.15,2.5,.65,C.background2,C.text2,17);arrow(s,5.25,5.10,5.25,4.58,C.text2);
 txt(s,'每段：起始双相机图、起始状态、25步动作',7.05,5.13,5.45,.78,18);
 takeaway(s,'按stage_type过滤，不硬筛task_id；每5步根据当前观测重新检索',6.35,C.accent2);
 notes(s,'训练库来自36个训练任务的360条建库轨迹，共12765个微示范条目。L1评测时再加入当前留出任务允许的一条支持示范，不能把其他留出任务的示范同时放进去。\n\n候选首先按阶段类型过滤，再由冻结检索编码器的余弦相似度取前三段。这里没有按任务ID硬筛，因此同阶段候选可以来自其他任务。每段只读取起始双相机图、起始状态和25步动作；每5步重新编码当前观测并检索。当前阶段是模拟器辅助条件，不能把结果算作自主阶段识别能力。');

 section('实验结果与分析');
 s=slide('实验设计：匹配数据与预算的四方法对照','03 实验结果与分析','来源：冻结计划及112个主结果JSON；G/R/K为L1，B无示范','实验结果与分析');
 table(s,[['方法','示范条件','比较作用'],['B','无示范，所有示范槽屏蔽','检查阶段提示和基础策略能力'],['G','本任务固定完整支持示范','全局上下文对照'],['R','同阶段随机三段','区分候选阶段与相似度排序'],['K','同阶段相似度前三段','检验当前检索方案']],.70,1.75,11.95,[1.2,5.1,5.65],17,.66);
 txt(s,'2个训练种子',.87,5.47,3.55,.43,23,C.accent1,true);txt(s,'20k训练步',4.70,5.47,3.25,.43,23,C.accent1,true);txt(s,'每任务50次评测',8.48,5.47,3.9,.43,23,C.accent1,true);
 takeaway(s,'四方法目标查询、数据划分和预算匹配；G与微示范压缩器的位置表结构不同');
 notes(s,'四个方法分别回答不同的问题。B屏蔽示范，G使用本任务固定完整示范，R从同阶段候选随机取三段，K按相似度取前三段。它们使用匹配的数据划分、目标查询和训练预算。G与微示范模型的位置表不同，因此不能声称所有模型的每个参数都相同。\n\n训练种子是42和43，统一训练20000步，主评测使用最终19999步检查点。评测seed为7，每任务50个初始状态。原布局和各位移条件每种子200次；交换只涉及O1、O2，每种子100次。所有方法都在相同模拟器辅助阶段条件下比较。');

 s=slide('原布局：全局示范G高于阶段检索K','03 实验结果与分析','来源：PSR原布局；每种子n=200；柱高为成功率，计数见讲稿与数据表','实验结果与分析');
 const labels=['种子42','种子43'];
 chart(s,pres.ChartType.bar,[... 'BGRK'].map(m=>({name:{B:'B 无示范',G:'G 全局示范',R:'R 同阶段随机',K:'K 相似度检索'}[m],labels,values:[42,43].map(q=>NUM.main[`${m}_s${q}_none`].pct)})),.72,1.85,8.20,4.48,{barDir:'col',grouping:'clustered',valAxisMaxVal:80});
 metric(s,'19.5 pp','G−K · 种子42',9.50,2.20,2.6,C.accent2);
 metric(s,'5.5 pp','G−K · 种子43',9.50,4.15,2.6,C.accent2);
 takeaway(s,'两个种子方向一致，但差距大小不同；只支持当前四任务与两个种子的观察');
 notes(s,'原布局下，G的两个种子分别成功126次和125次，K分别为87次和114次，分母都是200。G减K的差分别是19.5和5.5个百分点。B为47和22，R为20和27。\n\n因此，在本次既定评测中，阶段相似度检索没有超过全局示范。但种子间的差距大小变化明显，不能只选某一个种子写成普遍结论。G和K还在整轨迹覆盖、状态及动作长度和表示上不同，所以这里也不能把差距直接归因于缺少过程画面。');

 s=slide('布局位移：性能下降与种子差异同时存在','03 实验结果与分析','来源：PSR原布局、shift5、shift10；每个条件每种子n=200','实验结果与分析');
 for(let i=0;i<2;i++){
  const seed=[42,43][i];txt(s,`训练种子${seed}`,.92+i*6.25,1.64,5.45,.38,21,C.accent1,true);
  chart(s,pres.ChartType.line,['G','K'].map(m=>({name:m==='G'?'G 全局示范':'K 阶段检索',labels:['原布局','位移5cm','位移10cm'],values:['none','shift5','shift10'].map(p=>NUM.main[`${m}_s${seed}_${p}`].pct)})),.76+i*6.25,2.10,5.72,3.74,{chartColors:[THEME.colors.accent1,THEME.colors.accent2],valAxisMaxVal:80,showValue:false});
 }
 takeaway(s,'位移10cm时，K−G为−29.5 / −1.0个百分点；新实验应在同种子内配对比较');
 notes(s,'位移10厘米时，G的两个种子分别为80/200和33/200，K为21/200和31/200。K减G分别是负29.5和负1.0个百分点。位移5厘米时G为94和79，K为45和68。\n\n图中左右两个面板用相同尺度展示各个种子，避免合并平均值掩盖差异。这里要同时看到两件事：布局变化确实给策略带来了压力，训练随机性也会显著改变观察到的差距。因此，新多帧实验要优先在每个种子内部配对，再检查两个种子的效应方向。');

 s=slide('物体交换：成功集中于O2，不能只看合计','03 实验结果与分析','来源：PSR交换逐任务结果；每任务每种子n=50','实验结果与分析');
 for(let j=0;j<2;j++){
  const task=['O1','O2'][j];txt(s,task,.92+j*6.25,1.66,5.4,.35,23,C.accent1,true);
  chart(s,pres.ChartType.bar,[... 'BGRK'].map(m=>({name:m,labels,values:[42,43].map(seed=>NUM.main[`${m}_s${seed}_swap`].tasks[task].pct)})),.76+j*6.25,2.1,5.72,3.77,{barDir:'col',grouping:'clustered',showValue:j===1,dataLabelFontSize:11});
  if(j===0)txt(s,'四方法 × 双种子\n全部为0/50',1.65,3.2,3.65,1.1,25,C.accent2,true,{align:'center'});
 }
 takeaway(s,'B/R的交换成功全部来自O2；G/K在O1和O2均为零，泛化问题仍未解决',6.40,C.accent2);
 notes(s,'交换条件尤其需要拆开看。O1上四个方法、两个种子全部为0/50；O2上B为43/50和42/50，R为49/50和47/50，而G、K仍然都是零。\n\n如果只看合计，会误以为B或R已经有较好的交换能力。但这些成功全部来自O2，不能据此宣称普遍交换泛化，也不能单独归因为检索质量。后续多帧实验同样必须逐任务报告交换结果，并结合错目标、抓取和放置等失败类型分析。');

 s=slide('历史干预：对示范动作替换更敏感','03 实验结果与分析','独立历史CF*实验，种子42、同一最终模型；不与PSR跨协议混比','实验结果与分析');
 const hist=NUM.historical_cfstar_intervention_seed42;
 chart(s,pres.ChartType.bar,[{name:'成功率',labels:['仅替换图像','仅替换动作','正确示范'],values:['replace_images','replace_actions','correct'].map(k=>hist[k].pct)}],.72,1.94,8.15,4.28,{barDir:'bar',grouping:'clustered',showLegend:false,chartColors:[THEME.colors.accent1],catAxisLabelFontSize:17,valAxisMaxVal:80,dataLabelPosition:'outEnd'});
 metric(s,'4 / 200','仅替换示范动作',9.42,2.25,2.70,C.accent2);
 metric(s,'129 / 200','仅替换示范图像',9.42,4.13,2.70,C.accent1);
 takeaway(s,'替换可能改变输入分布；敏感性差异是诊断线索，不能单独证明机制');
 notes(s,'这页来自独立的历史CF*实验，而不是前面的PSR训练条件。正确示范成功138/200；仅替换示范动作后为4/200；仅替换示范图像为129/200，三者使用同一个最终模型。\n\n它表明该设置对动作替换更敏感，也提醒我们不能仅根据策略接收了图像，就认为它充分利用了图像内容。不过替换会改变输入分布，所以这一干预不能单独证明因果机制，更不能与PSR成绩混合成一个统一协议下的排名。');

 section('研究假设与验证计划');
 s=slide('研究假设：局部微示范可能缺少过程画面','04 研究假设与验证计划','示意画面；G/K还存在轨迹覆盖、状态/动作长度及表示差异','研究假设与验证计划');
 txt(s,'全局G：覆盖整条示范',.86,1.85,5.5,.5,23,C.accent1,true);txt(s,'局部K：只有片段起始画面',7.05,1.85,5.5,.5,23,C.accent1,true);
 rect(s,.73,2.53,5.80,2.66,C.background2,C.background2,true);rect(s,6.82,2.53,5.80,2.66,C.background2,C.background2,true);
 for(let i=0;i<8;i++)pair(s,.98+i*.65,3.18,.52,.89,i/7);
 for(let i=0;i<3;i++)pair(s,7.24+i*1.65,3.10,1.03,1.03,0,i>0);
 actionStrip(s,7.24,4.48,4.65);txt(s,'25步动作仍提供时序',7.24,4.72,4.65,.31,15,C.text2);
 txt(s,'待检验：补充中间／末端观测，是否帮助策略适应当前场景？',.88,5.61,11.85,.56,23,C.accent2,true);
 notes(s,'这里要避免一个容易产生的误解：K并不是完全没有时间信息，它仍然接收25步动作序列。我们具体怀疑的是，策略看不到该片段中间和末端的视觉状态变化。\n\nG在完整示范上提供8个时刻画面，K的每个片段只提供起点。但两者还存在全局目标覆盖、状态和动作长度、表示结构等差异，因此已有比较不能唯一归因。下一步需要在同一批检索条目上改变图像时间覆盖，其余因素保持不变。图上的画面只是输入组织示意。');

 s=slide('核心消融：用REP3隔离新增时间内容','04 研究假设与验证计划','来源：pi05_micro_video/GOAL.md；画面为示意，放大一个片段，实际每次检索3段','研究假设与验证计划');
 const variants=[['F1',[0],[0]],['REP3',[0,12,24],[0,0,0]],['VID3',[0,12,24],[0,.5,1]],['VID8',[0,3,7,10,14,17,21,24],[0,.125,7/24,10/24,14/24,17/24,21/24,1]]];
 variants.forEach((v,i)=>{const y=1.98+i*1.05;txt(s,v[0],.81,y+.10,1.05,.42,20,i===2?C.accent2:C.accent1,true);line(s,2.12,y+.39,8.65,y+.39,C.accent5,false,'solid',.7);v[1].forEach((off,j)=>pair(s,2.13+off/24*5.95,y,.50,.77,v[2][j]));});
 rect(s,9.20,1.93,3.42,4.33,C.background2,C.background2,true);
 txt(s,'固定条件',9.48,2.20,2.80,.4,23,C.accent1,true);
 txt(s,'3段 × 双相机\n每段1个起始状态\n每段25步动作\n128个示范令牌',9.48,2.98,2.80,2.12,19);
 txt(s,'REP3与VID3名义时间槽同为0、12、24，区别仅在图像内容',.85,6.15,11.7,.30,15,C.accent2,true);
 txt(s,'每次查询图片数：6 / 18 / 18 / 48',.85,6.57,11.7,.30,14,C.text2);
 notes(s,'F1只给起始图像。REP3把同一张起始图重复三次，但名义时间槽与VID3一致，都是0、12、24。VID3在这些时间位置使用对应真实观测。因此，VID3对REP3是最严格的新增图像内容对照。\n\nVID8使用0、3、7、10、14、17、21、24，共8个时刻。三检索槽和双相机不变，所以每次查询的支持图片数分别为6、18、18和48。每段仍只有一个起始状态和25步动作，最终压缩令牌数保持128。末端偏移24不自动等于执行完25步之后的观测，也不等于任务成功画面。');

 s=slide('验证计划：先检验内容，再评估密度与成本','04 研究假设与验证计划','预定比较，不是新实验结果；当前未发现F1/REP3/VID3/VID8评测产物','研究假设与验证计划');
 table(s,[['比较','回答的问题','解释边界'],['VID3 对 REP3','新增时间内容是否有益？','图片数、时间槽和计算结构一致'],['VID3 对 F1','整体多帧方案是否更好？','同时改变图片数量与内容'],['VID8 对 VID3','更密集覆盖是否值得？','计算量不同，且没有REP8对照']],.70,1.86,11.95,[2.50,4.30,5.15],17,.74);
 txt(s,'原布局／位移10cm为主指标',.88,5.40,6.3,.48,22,C.accent1,true);
 txt(s,'两个种子内配对，再合并检查',7.15,5.40,5.2,.48,20,C.accent1,true);
 takeaway(s,'报告差值、95%配对区间、McNemar与Holm校正；历史K不能替代本轮重训F1',6.35,C.accent2);
 notes(s,'主比较先固定为VID3对REP3，原布局和位移10厘米是两个主要指标。VID3对F1回答整体方案收益，但不能独自说明收益来自时间内容；VID8对VID3还涉及计算量差异，并且没有REP8，因此属于探索性剂量比较。\n\n统计上，在每个种子内部按任务和初始状态配对，报告差值、95%配对区间、精确McNemar及Holm校正。任务书还预定了实用门槛和两个种子方向要求。当前没有发现这四个新变体的评测产物，所以本页展示的是计划，不填预测分数，也不把历史K当成新F1。');

 s=slide('局限与下一步：先完成受控主对照','04 研究假设与验证计划','来源：本轮固定条件、解释边界与完成标准','研究假设与验证计划');
 const limits=[['模拟器辅助阶段','还不能评价自主阶段识别'],['四任务、两个训练种子','不代表任意新任务的总体收益'],['固定128个示范令牌','新增画面可能仍受表示容量约束']];
 limits.forEach((v,i)=>{node(s,v[0],.82,1.88+i*1.16,4.55,.73,C.background2,C.accent1,21);txt(s,v[1],5.73,1.88+i*1.16,6.75,.73,21);});
 txt(s,'后续顺序',.86,5.62,2.05,.40,20,C.accent1,true);
 txt(s,'完成主对照 → 分解失败与成本 → 再决定是否引入全局目标信息',3.01,5.62,9.15,.60,18,C.text1,true);
 notes(s,'目前有三个主要边界。第一，阶段来自模拟器辅助条件；第二，只有四个留出任务和两个训练种子；第三，最终示范令牌预算固定为128，增加图片并不保证信息被保留下来。\n\n因此，我们会先完成本轮严格对照，结合跨阶段片段、末尾填充、错目标、抓取、放置和计算成本分析收益。全局目标与局部片段结合是后续可考虑的方向，但不应该混进本轮，否则会同时改变多个因素，削弱这次实验的解释能力。');

 s=slide('总结与答辩讨论','04 研究假设与验证计划','研究结论以当前评测范围为界；新方案保持待验证状态','研究假设与验证计划');
 const close=[['已测得','当前阶段检索未超过全局示范',C.accent1],['待检验','补充过程画面能否改善策略泛化',C.accent2],['关键下一步','VID3 对 REP3的双种子受控验证',C.accent1]];
 close.forEach((v,i)=>{const x=.78+i*4.13;rect(s,x,2.0,3.70,3.55,C.background2,C.background2,true);txt(s,v[0],x+.28,2.35,3.14,.5,24,v[2],true);txt(s,v[1],x+.28,3.35,3.14,1.48,24,C.text1,true);});
 txt(s,'敬请批评指正',.85,6.19,11.6,.43,21,C.text2,false,{align:'center'});
 notes(s,'最后用三个层次结束。已经测得的是：在当前匹配协议中，阶段相似度检索没有超过全局示范。尚未回答的是：补充支持示范的过程画面，能否让策略更好地适应当前执行场景。\n\n最关键的下一步不是直接加更多图片，而是先完成VID3对REP3的双种子受控比较，把时间内容与图片数量、计算结构分开。如果结果无提升，也应完整报告，并把结论限定在当前检索键、输入组织和令牌预算下。以上是我的汇报，欢迎各位老师提出问题。');

 section('备份与来源');
 s=slide('备份A：输入与检索规则核对','备份与来源','来源：当前模型、策略实现及多帧任务书','备份与来源');
 table(s,[['条件','图像与状态','动作与检索'],['全局G','完整轨迹8时刻；128步状态','128步动作；本任务固定支持'],['当前K','3段各起始双相机图；各1状态','每段25步；同阶段余弦前三段'],['多帧变体','图像时间维1 / 3 / 3 / 8','检索、状态、动作与压缩预算不变'],['闭环执行','各模型依据自己的当前观测','每5步重检索；ID可不同']],.70,1.90,11.95,[2.05,4.75,5.15],16,.76);
 takeaway(s,'支持示范的后续观测可用；当前执行回合的未来图像和动作不可用');
 notes(s,'这一页用于澄清实现细节。G是本任务固定的一条允许支持示范；K主过滤是阶段类型，而不是任务ID。微示范三个片段不能拼接成一条连续75步轨迹，必须保留片段标记和段内位置。\n\n新多帧实验训练时，同一查询使用相同检索ID和排序，但闭环中策略走出不同轨迹后，各自观测不同，后续检索ID可以不同。额外中间、末端画面只进入策略，不改变检索编码器。只允许访问已经完整提供的支持示范，不能使用当前执行的未来观测。');

 s=slide('备份B：结果与方法来源','备份与来源','完整路径、原始计数与哈希清单随PPT一并保存','备份与来源');
 const srcs=[['主实验','PSR四方法、双种子，5,600次主评测'],['前序索引','ctx_index 与 layout_test，独立协议报告'],['方法实现','rank / policy / train_data / ContextFlow'],['待验证设计','pi05_micro_video任务书与双机角色计划']];
 srcs.forEach((v,i)=>{const x=.80+(i%2)*6.15,y=1.90+Math.floor(i/2)*2.10;rect(s,x,y,5.68,1.70,C.background2,C.background2,true);txt(s,v[0],x+.25,y+.24,5.15,.42,23,C.accent1,true);txt(s,v[1],x+.25,y+.85,5.15,.62,18);});
 notes(s,'主实验数字来自pi05_stage_retrieval/outputs/eval中的逐回合JSON，并与布局记录、最终检查点、允许支持回合和阶段来源核对。5,600次主评测在primary_trials.csv中逐条保留。\n\n固定示范索引实验和历史CF*干预来自ctx_index与layout_test，各自单独报告。方法的关键证据在psr/rank.py、policy.py、train_data.py和contextflow/model.py。新多帧研究以pi05_micro_video/GOAL.md为方案依据，目前没有把未得到的结果写进汇报。安装的新codex-ppt已经完成；本文件是采用其答辩风格参考、由原生PowerPoint能力制作的可编辑版本，不是整页AI图片生成流水线的输出。');
}

async function main(){
 fs.mkdirSync(DIR,{recursive:true});
 build();
 for(const r of LOG){
  if(r.x<0||r.y<0||r.x+r.w>W+.01||r.y+r.h>H+.01)throw new Error('Outside slide: '+JSON.stringify(r));
 }
 const filename=path.join(DIR,'ICL_PI05_Defense_Editable.pptx');
 await pres.writeFile({fileName:filename});
 await applyTheme(filename,THEME);
 fs.writeFileSync(path.join(DIR,'speech.md'),'# 中文论文答辩风格演讲稿\n\n'+NOTES.map(n=>`## Slide ${n.slide}: ${n.title}\n\n${n.text}\n`).join('\n'));
 fs.writeFileSync(path.join(DIR,'slide_content.json'),JSON.stringify(CONTENT,null,2));
 fs.writeFileSync(path.join(DIR,'chart_data.json'),JSON.stringify(CHARTS,null,2));
 fs.writeFileSync(path.join(DIR,'layout_objects.json'),JSON.stringify(LOG,null,2));
 fs.writeFileSync(path.join(DIR,'theme.json'),JSON.stringify(THEME,null,2));
 fs.writeFileSync(path.join(DIR,'BUILD_PROVENANCE.json'),JSON.stringify({format:'native editable PowerPoint',
  slide_count:slideId,main_slides:18,appendix_slides:2,native_charts:CHARTS.length,speaker_notes:NOTES.length,
  style_source:'/root/.codex/skills/codex-ppt/references/科研答辩风.md',
  renderer:'PptxGenJS; mandatory OOXML validation and LibreOffice visual review follow',
  codex_ppt_installed:true,codex_ppt_image_pipeline_executed:false,
  user_authorized_native_workflow:true,outline_approved:true,further_confirmations_waived:true,
  user_choice:'确认大纲与配图，改用原生可编辑PPT，后续直接完成',
  reason:'The requested presentation is delivered using available native PowerPoint capabilities; the image-only skill workflow has no callable image backend in this session.',
  source_numbers:path.join(ROOT,'pi05_micro_video/research_figures/numbers.json'),
  source_outline:path.join(OUTLINE,'outline.md')},null,2));
 console.log(JSON.stringify({file:filename,slides:slideId,nativeCharts:CHARTS.length,notes:NOTES.length}));
}
main().catch(e=>{console.error(e.stack);process.exit(1)});
