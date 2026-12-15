"""Publication-style static plots from the completed paired records; no model access."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import random
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from protocol import MAIN,PREFIX_PAIRS,TASKS,load,require,save_json


def rate_stats(rows):
    rng=random.Random(4512);groups=[[r for r in rows if r['task']==k] for k in TASKS]
    draws={k:[] for k in MAIN}
    for _ in range(5000):
        sample=[r for group in groups for r in rng.choices(group,k=len(group))]
        for k in MAIN:
            draws[k].append(100*sum(r[k] for r in sample)/len(sample))
    result={}
    for k in MAIN:
        dd=sorted(draws[k]);n=len(rows);ok=sum(r[k] for r in rows)
        result[k]=dict(n=n,success=ok,pct=100*ok/n,lo=dd[124],hi=dd[4874])
    return result


def main(out):
    diag=load(out/'diagnostics.json');require(diag['verified'],'run details.py first')
    figures=out/'figures';figures.mkdir(exist_ok=True)
    metrics=load(out/'test/metrics.json');pairs=list(csv.DictReader((out/'test/pairs.csv').open()))
    rows=[dict(task=k,**{a:int(t['arms'][a]['success']) for a in MAIN})
          for k in TASKS for t in load(out/'test'/(k+'.json'))['trials'] if t['arms']]
    rates=rate_stats(rows)
    traces=list(csv.DictReader((out/'test/paired_traces.csv').open()))
    plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    figure_data=dict(source='test/*.json, test/by_task.csv, test/pairs.csv, test/paired_traces.csv, diagnostics.json',
                     source_commit=diag['source_commit'],runtime_version=diag['runtime_version'],
                     rate_bootstrap_draws=5000,rate_bootstrap_seed=4512,success_rates=rates)

    def save(fig,name,source):
        for ext in ('png','pdf','svg'):
            metadata={('Subject' if ext=='pdf' else 'Description'):source}
            fig.savefig(figures/(name+'.'+ext),dpi=180,metadata=metadata)
        plt.close(fig)

    def bars(ax,keys,labels,title):
        vals=[rates[k]['pct'] for k in keys];x=np.arange(len(keys))
        err=[[rates[k]['pct']-rates[k]['lo'] for k in keys],[rates[k]['hi']-rates[k]['pct'] for k in keys]]
        ax.bar(x,vals,width=.65,color=['#808080' if k=='empty' else '#2477a4' if k in ('S1','S3') else '#d88b32' for k in keys],yerr=err,capsize=4)
        for i,k in enumerate(keys):
            s=rates[k];ax.text(i,s['hi']+2,f"{s['success']}/{s['n']}",ha='center',fontsize=9)
        ax.set(xticks=x,xticklabels=labels,ylim=(0,105),ylabel='第二次尝试成功率（%）',title=title)

    fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained')
    bars(ax,['empty','S1','S2','S3','S4'],['empty\n空历史','S1\nF→F','S2\nP→P','S3\nP→F','S4\nF→P'],
         f"四组历史切换（共同首败 F₀={len(rows)}；第25步后切换）")
    fig.supxlabel('误差线为5,000次任务内初态配对重采样的逐项95%区间；复核不并入主表。',fontsize=9)
    save(fig,'switch_success','Source: test/*.json and test/by_task.csv; conditional first-failure cohort; 5000 paired within-task bootstrap draws, seed4512. '+json.dumps({k:rates[k] for k in ['empty','S1','S2','S3','S4']}))

    fig,axs=plt.subplots(1,2,figsize=(12,5.4),layout='constrained',sharey=True)
    for ax,(a,b) in zip(axs,PREFIX_PAIRS):
        for i,key in enumerate([*TASKS,'all']):
            r=next(x for x in (diag['primary'] if key=='all' else diag['task_primary'])
                   if x['A']==a and x['B']==b and (key=='all' or x['task']==key))
            yy=6-i;color='#111111' if key=='all' else '#2477a4'
            ax.plot([r['lo'],r['hi']],[yy,yy],lw=2,color=color)
            ax.scatter([r['delta_pp']],[yy],s=36,color=color,marker='D' if key=='all' else 'o')
            ax.annotate(f"n={r['n']}, {r['A_wins']}:{r['B_wins']}",(r['delta_pp'],yy),xytext=(3,8),textcoords='offset points',fontsize=8)
        overall=next(x for x in diag['primary'] if x['A']==a and x['B']==b)
        ax.axvline(0,color='grey',lw=.8)
        ax.set(xlim=(-105,105),ylim=(-.6,7),xlabel='后段保留或换入F的配对收益（百分点）',
               title=f"{a} − {b}\n总体 Holm p={overall['holm']:.4g}")
    axs[0].set(yticks=range(7),yticklabels=['合计',*reversed(list(TASKS))])
    fig.suptitle('两项固定主比较：标注为 n、仅左:仅右；区间未作多重校正',fontsize=11)
    save(fig,'switch_pairs','Source: test/pairs.csv and diagnostics.json; task-specific paired CIs from5000 draws; only two overall tests receive Holm adjustment. '+json.dumps(diag['primary']))

    def contrasts(ax,comparisons,labels,title):
        for i,(a,b) in enumerate(comparisons):
            r=next(x for x in pairs if x['task']=='all' and x['A']==a and x['B']==b)
            delta,lo,hi=map(float,(r['delta_pp'],r['lo'],r['hi']))
            ax.plot([lo,hi],[i,i],lw=2,color='#2477a4');ax.scatter([delta],[i],s=35,color='#2477a4')
            ax.annotate(f"{r['A_wins']}:{r['B_wins']}, p={float(r['p_exact_nominal']):.3g}",
                        (delta,i),xytext=(4,8),textcoords='offset points',fontsize=8)
        ax.axvline(0,color='grey',lw=.8);ax.set(yticks=range(len(labels)),yticklabels=labels,
            ylim=(-.6,len(labels)-.2),xlim=(-100,100),xlabel='配对成功率差（百分点）',title=title)

    fig,axs=plt.subplots(1,2,figsize=(13,5.2),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    bars(axs[0],['empty','V','Q','U','VQ','VU','QU','S1'],['空','V','Q','U','VQ','VU','QU','VQU\nS1'],
         '历史模态子集（当前观测和指令始终保留）')
    contrasts(axs[1],[('S1','QU'),('S1','VU'),('S1','VQ')],['移除图像：S1−QU','移除状态：S1−VU','移除命令：S1−VQ'],'移除模态的探索性差值（原始p）')
    save(fig,'modality_ablation','Source: test/*.json, test/by_task.csv, test/pairs.csv; V=two historical cameras, Q=state, U=pre-rotation commands. Masked after compressors before historical transformer. '+json.dumps({k:rates[k] for k in ['empty','V','Q','U','VQ','VU','QU','S1']}))

    fig,axs=plt.subplots(1,2,figsize=(13,5.3),layout='constrained')
    bars(axs[0],['S1','S2','X1','X2'],['S1\n图F/向量F','S2\n图P/向量P','X1\n图F/向量P','X2\n图P/向量F'],'保持VQU：图像与向量采样交叉')
    contrasts(axs[1],[('X1','S2'),('S1','X2'),('X2','S2'),('S1','X1')],
               ['换图：X1−S2','换图：S1−X2','换向量：X2−S2','换向量：S1−X1'],'交叉采样探索性配对（原始p）')
    save(fig,'cross_sampling','Source: test/by_task.csv and test/pairs.csv. F=full first failure, P=25 uniformly spaced moments across the full failure; Q and U share their schedule. '+json.dumps({k:rates[k] for k in ['S1','S2','X1','X2']}))

    fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout='constrained');colors=['#2477a4','#d88b32']
    trace_data=[]
    for color,(a,b) in zip(colors,PREFIX_PAIRS):
        sub=[r for r in traces if r['pair']==a+'-'+b];times=[25,30,40,50,60,70];mid=[];low=[];high=[];ns=[]
        for t in times:
            vals=[float(r[f'gap_{t}_mm']) for r in sub if r[f'gap_{t}_mm']]
            ns.append(len(vals));mid.append(statistics.median(vals) if vals else float('nan'))
            lo,hi=np.quantile(vals,[.25,.75]) if vals else [float('nan')]*2;low.append(float(lo));high.append(float(hi))
        axs[0].plot(times,mid,'o-',color=color,label=a+' / '+b)
        axs[0].fill_between(times,low,high,color=color,alpha=.14)
        for t,v,n in zip(times,mid,ns):axs[0].annotate(f"n={n}",(t,v),xytext=(3,5 if color==colors[0] else -12),textcoords='offset points',fontsize=7,color=color)
        vals=sorted(float(r['post_xy_gap_deg']) for r in sub if r['post_xy_gap_deg'])
        if vals:axs[1].step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',color=color,label=f"{a}/{b} n={len(vals)}")
        trace_data.append(dict(pair=a+'-'+b,steps=times,eligible=ns,median_mm=mid,q25_mm=low,q75_mm=high,
                               angle_n=len(vals),angle_median_deg=statistics.median(vals) if vals else None))
    axs[0].set(xlabel='实际执行命令数',ylabel='三维末端位置差（mm）',title='切换后的轨迹分离：中位数与四分位带')
    axs[0].legend();axs[1].set(xlabel='第26–30条XY命令合向量绝对夹角（°）',ylabel='累计比例',ylim=(0,1.04),title='切换后首5步命令：有效配对经验分布');axs[1].legend()
    fig.supxlabel('仅双方到达该步的配对入图；位置差描述分离程度，不代表任务误差。第25步应严格为0。',fontsize=9)
    save(fig,'post_switch_traces','Source: test/paired_traces.csv and test/trace_stats.csv. Distances at actual executed steps; ribbons are interquartile ranges, not CIs. Direction excludes missing five-step blocks and near-zero sums. '+json.dumps(trace_data))
    figure_data['trace_profiles']=trace_data
    save_json(out/'figure_data.json',figure_data)
    print('Exported5figure groups as PNG/PDF/SVG, with source descriptions and eligible denominators.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
