"""Build a read-only, source-audited visual explanation of ctx_index.

Run: python3 -B reports/ctx_index_visual_20261210/src/build.py
No model, simulator, training or evaluation is started. Only this report directory is written.
"""
from __future__ import annotations

import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(OUT / '.mplconfig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.unicode_minus': False, 'svg.fonttype': 'none', 'figure.facecolor': 'white'})
CI = ROOT / 'ctx_index'
SOURCE = CI / 'outputs/report/numbers.json'
N = json.loads(SOURCE.read_text())
COLORS = {'U': '#4263b5', 'K': '#ce8720', 'L': '#159b85', 'GL': '#8854b3'}
LABELS = {'cf_a2': 'U / CF*', 'ci_k': 'K / 关键帧', 'ci_l': 'L / 局部窗口',
          'ci_gl': 'GL / 全局+局部', 'replay_phase': '阶段对齐回放', 'ci_u_s43': 'U seed43',
          'ci_k_s43': 'K seed43', 'rl_mate_nat_shf': 'v9 / U', 'ci_v9_k': 'v9 / K',
          'b1': 'B1 / 单示范微调', 'track_oracle': '真值定位轨迹迁移'}
TASKS = {'S1': ('libero_spatial', 3), 'S2': ('libero_spatial', 8),
         'O1': ('libero_object', 7), 'O2': ('libero_object', 5),
         'TO1': ('libero_object', 9), 'TO2': ('libero_object', 4)}
MANIFEST = {}
FIGURES = []


def read(path):
    path = Path(path)
    b = path.read_bytes()
    MANIFEST[str(path.relative_to(ROOT))] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    return json.loads(b)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


INDEX = module('ctx_visual_index_source', CI / 'code/contextflow/ctx_index.py')
DIAG = module('ctx_visual_dtw_source', CI / 'code/contextflow/ctx_diag.py')
STATS = module('ctx_visual_stats_source', CI / 'scripts/ci_stats.py')


def resolve(path):
    return Path(path.replace('$ZW', str(ROOT)))


def result_path(model, perturb, task):
    if model in {'cf_a2', 'cf_a2_demo_siglip', 'b1', 'b0', 'vid_a_robot'}:
        folder = ROOT / 'layout_test/outputs/eval'
    elif model in {'rl_mate_nat_shf', 'rl_mate_nat_shf_s43', 'rl_cpl', 'rl_cpl_s43',
                   'replay_open', 'replay_state', 'track_oracle'}:
        folder = ROOT / 'relayout/outputs/eval'
    else:
        folder = CI / 'outputs/eval'
    suite, tid = TASKS[task]
    return folder / model / perturb / suite / f'task_{tid:02d}.json'


def close_where(trial):
    c = trial['first_close']
    if c is None:
        return 'none'
    if trial['perturb'] == 'none':
        return 'closed'
    return 'old' if c['dist_target_old'] < c['dist_target_new'] else 'new'


SUMMARY = {}


def summarize(path):
    path = Path(path)
    if path in SUMMARY:
        return SUMMARY[path]
    r = read(path)
    lay = read(path.with_name(path.stem + '.layout.json'))
    assert r['num_trials'] == 50 and len(r['trials']) == 50
    assert [t['init_state'] for t in r['trials']] == list(range(50))
    assert r['args']['seed'] == 7 and r['args']['replan_steps'] == 5
    succ = {t['init_state']: bool(t['success']) for t in r['trials']}
    assert sum(succ.values()) == r['num_success']
    where = {t['init_state']: close_where(t) for t in lay['trials']}
    out = {'success': sum(succ.values()), 'n': 50, 'succ': succ, 'where': where,
           'perturb': r['args']['perturb'], 'prompt': r['prompt'], 'code_version': r.get('code_version')}
    SUMMARY[path] = out
    return out


def audit_aggregate(a):
    ss = [summarize(resolve(p)) for p in a['files']]
    assert sum(s['success'] for s in ss) == a['success']
    assert sum(s['n'] for s in ss) == a['n']
    assert a['success'] == sum(a['per_task'].values())
    assert abs(a['success'] / a['n'] - a['rate']) < 1e-12
    fc = Counter(x for s in ss for x in s['where'].values())
    assert dict(fc) == a['first_close'], (dict(fc), a['first_close'])
    if a.get('nearer_old_frac') is not None:
        assert abs(a['nearer_old_frac'] - fc['old'] / (fc['old'] + fc['new'])) < 1e-12


def success_map(model, metric):
    a = N['tables'][model][metric]
    keys = list(a['per_task'])
    assert len(keys) == len(a['files'])
    return {(k, i): b for k, p in zip(keys, a['files']) for i, b in summarize(resolve(p))['succ'].items()}


def audit():
    read(SOURCE)
    n_aggregates = 0
    for table in N['tables'].values():
        for a in table.values():
            audit_aggregate(a)
            n_aggregates += 1
    for variants in N['q2']['d'].values():
        for kind in ('dact', 'dimg'):
            audit_aggregate(variants[kind])
            n_aggregates += 1
    n_pairs = 0
    for model, metrics in N['q1']['single_seed'].items():
        for metric, saved in metrics.items():
            actual = STATS.paired(success_map(model, metric), success_map('cf_a2', metric))
            for field in ('success_a', 'success_b', 'both', 'only_a', 'only_b', 'neither', 'n'):
                assert actual[field] == saved[field]
            assert abs(actual['p'] - saved['p']) < 1e-12
            assert np.allclose(actual['ci_pp'], saved['ci_pp'], atol=1e-10)
            n_pairs += 1
    for metric, v in N['q1']['best'].items():
        sa, sb = {}, {}
        for seed, aa, bb in [(42, 'ci_k', 'cf_a2'), (43, 'ci_k_s43', 'ci_u_s43')]:
            sa.update({(seed, *k): b for k, b in success_map(aa, metric).items()})
            sb.update({(seed, *k): b for k, b in success_map(bb, metric).items()})
        actual = STATS.paired(sa, sb)
        assert actual['success_a'] == v['pooled']['success_a']
        assert actual['success_b'] == v['pooled']['success_b']
        assert abs(actual['p'] - v['pooled']['p']) < 1e-12
        assert np.allclose(actual['ci_pp'], v['pooled']['ci_pp'], atol=1e-10)
        n_pairs += 1
    return {'aggregate_metrics_verified': n_aggregates, 'paired_comparisons_verified': n_pairs,
            'result_cells_verified': len(SUMMARY), 'trials_in_verified_cells': 50 * len(SUMMARY)}


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    FIGURES.append(name)


def title(fig, main, sub):
    fig.suptitle(main, fontsize=15, fontweight='bold', y=1.02)
    fig.text(0.5, -0.015, sub, ha='center', fontsize=9, color='#5b6471')


def main_scores():
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 4.2), sharey=True)
    for ax, perturb, label in zip(axes, ('none', 'shift5', 'shift10', 'swap'),
                                  ('原布局', '目标移动5cm', '目标移动10cm', '目标/干扰物交换')):
        for i, (idx, model) in enumerate(zip(('U', 'K', 'L', 'GL'), ('cf_a2', 'ci_k', 'ci_l', 'ci_gl'))):
            a = N['tables'][model]['held|' + perturb]
            y = 100 * a['rate']
            lo, hi = (100*x for x in a['wilson'])
            ax.bar(i, y, color=COLORS[idx], width=.67)
            ax.errorbar(i, y, yerr=[[max(0, y-lo)], [max(0, hi-y)]], color='#344054', capsize=3, lw=1)
            ax.text(i, y + 6.8, f"{a['success']}/{a['n']}", ha='center', fontsize=9)
        ax.set_xticks(range(4), ['U', 'K', 'L', 'GL'])
        ax.set_title(label)
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=.15)
    axes[0].set_ylabel('成功率（%）')
    title(fig, '只换示范索引：局部窗口未带来提升', '种子42；前三项各200次，交换只测O1/O2共100次；误差线为Wilson 95%区间。')
    fig.tight_layout()
    save(fig, '01_main_results')


def per_task():
    models = ['cf_a2', 'ci_k', 'ci_l', 'ci_gl']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for ax, perturb, label in zip(axes, ('none', 'shift10'), ('原布局', '移动10cm')):
        vals = np.array([[N['tables'][m]['held|' + perturb]['per_task'][k] for k in ['S1','S2','O1','O2']] for m in models])
        ax.imshow(vals, vmin=0, vmax=50, cmap='YlGnBu', aspect='auto')
        for (i, j), v in np.ndenumerate(vals):
            ax.text(j, i, f'{v}/50', ha='center', va='center', color='white' if v>=30 else '#152330', fontsize=11)
        ax.set_xticks(range(4), ['S1', 'S2', 'O1', 'O2'])
        ax.set_yticks(range(4), ['U', 'K', 'L', 'GL'])
        ax.set_title(label)
    title(fig, '总分之外：各任务的变化方向不同', '例如L在移动10cm的O1/O2仅3/50、16/50；不能把总分下降全部归于某一个任务。')
    fig.tight_layout()
    save(fig, '02_per_task')


def paired_forest():
    rows = [('K seed42', N['q1']['single_seed']['ci_k']), ('L seed42', N['q1']['single_seed']['ci_l']),
            ('GL seed42', N['q1']['single_seed']['ci_gl'])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, metric, lab in zip(axes, ('held|none', 'held|shift10'), ('原布局', '移动10cm')):
        ys = []
        for y, (name, ms) in enumerate(rows):
            v = ms[metric]
            lo, hi = v['ci_pp']
            ax.plot([lo,hi],[y,y], color='#4b5563', lw=2)
            ax.scatter(v['diff_pp'], y, s=65, color=COLORS[name.split()[0]], zorder=3)
            ax.text(12, y, f"{v['diff_pp']:+.1f}pp / p={v['p']:.3g}", va='center', fontsize=9)
            ys.append(name)
        v=N['q1']['best'][metric]['pooled']
        ax.plot(v['ci_pp'], [4,4], color='#344054', lw=3)
        ax.scatter(v['diff_pp'],4,marker='D',s=70,color='#172b4d',zorder=3)
        ax.text(12,4,f"{v['diff_pp']:+.2f}pp / p={v['p']:.3g}",va='center',fontsize=9)
        ax.axvline(0,color='#777',lw=1)
        ax.axvline(10,color='#aaa',ls='--',lw=.9)
        ax.set_xlim(-31,38)
        ax.set_yticks([0,1,2,4],ys+['K 两种子合并'])
        ax.set_title(lab)
        ax.set_xlabel('相对同种子U的成功率差（百分点）')
    axes[0].set_ylim(4.8, -.8)
    title(fig, '效果大小与不确定性：没有支持换索引的正增益', '线段为原报告Newcombe配对95%区间；合并结果仅针对K，不代表L/GL也完成第二种子验证。')
    fig.tight_layout()
    save(fig,'03_paired_effects')


def seed_plot():
    fig, axes=plt.subplots(1,2,figsize=(10.6,4.0),sharey=True)
    for ax,metric,lab in zip(axes,('held|none','held|shift10'),('原布局','移动10cm')):
        for idx, mods in [('U',['cf_a2','ci_u_s43']),('K',['ci_k','ci_k_s43'])]:
            vals=[100*N['tables'][m][metric]['rate'] for m in mods]
            ax.plot([42,43],vals,'o-',color=COLORS[idx],lw=2,label=idx)
            for x,v,m in zip([42,43],vals,mods):
                a=N['tables'][m][metric]
                ax.annotate(f"{a['success']}/{a['n']}",(x,v),xytext=(0,9 if idx=='K' else -17),textcoords='offset points',ha='center')
        ax.set_xticks([42,43],['训练种子42','训练种子43'])
        ax.set_xlim(41.8,43.2)
        ax.set_ylim(10,85)
        ax.set_title(lab)
        ax.grid(axis='y',alpha=.2)
        ax.legend()
    axes[0].set_ylabel('成功率（%）')
    title(fig,'K的第二个种子：原布局有交叉，位移测试仍无提升','种子42用于选择best；种子43复核同一批任务，不能当作新增任务集。')
    fig.tight_layout()
    save(fig,'04_seed_check')


def old_position_and_swap():
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.4))
    models=['cf_a2','ci_k','ci_l','ci_gl','replay_phase','b1','track_oracle']
    labels=['U','K','L','GL','阶段回放','B1','真值迁移']
    for x,m,lab in zip(range(len(models)),models,labels):
        a=N['tables'][m]['held|shift10']
        fc=a['first_close']
        axes[0].bar(x,fc.get('old',0)/2,color='#c55a52',label='靠近老位置' if x==0 else None)
        axes[0].bar(x,fc.get('new',0)/2,bottom=fc.get('old',0)/2,color='#3a9d86',label='靠近新位置' if x==0 else None)
        axes[0].bar(x,fc.get('none',0)/2,bottom=(fc.get('old',0)+fc.get('new',0))/2,color='#d5dae1')
        axes[0].text(x,fc.get('old',0)/4,f"{fc.get('old',0)}",ha='center',va='center',color='white' if fc.get('old',0)>20 else '#111',fontsize=9)
    axes[0].set_xticks(range(len(models)),labels,rotation=18)
    axes[0].set_ylim(0,113)
    axes[0].set_ylabel('全部200次中的占比（%）')
    axes[0].set_title('移动10cm：第一次合夹爪去了哪里')
    axes[0].legend(loc='upper center',ncol=2,fontsize=8)
    for x,m in enumerate(['rl_mate_nat_shf','rl_mate_nat_shf_s43','ci_v9_k']):
        a=N['tables'][m]['held|swap']
        axes[1].bar(x,100*a['rate'],color=['#4263b5','#8c9bc2','#ce8720'][x])
        axes[1].text(x,100*a['rate']+1.5,f"{a['success']}/{a['n']}",ha='center')
    axes[1].set_xticks([0,1,2],['v9-U\nseed42','v9-U\nseed43','v9-K\nseed42'])
    axes[1].set_ylim(0,35)
    axes[1].set_ylabel('交换成功率（%）')
    axes[1].set_title('v9换K：交换从22/100降至2/100')
    title(fig,'时间索引没有解决空间与身份对应','左图老/新按首次合夹爪的末端位置定义，不能直接等同于实际抓住哪个物体；真值迁移使用额外位置信息。')
    fig.tight_layout()
    save(fig,'05_spatial_failures')


def ablations():
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    x=np.arange(3)
    for offset,m,idx in [(-.18,'cf_a2','U'),(.18,'ci_k','K')]:
        aa=[N['tables'][m]['held|none'],N['q2']['d'][m]['dact'],N['q2']['d'][m]['dimg']]
        vals=[100*a['rate'] for a in aa]
        axes[0].bar(x+offset,vals,width=.34,color=COLORS[idx],label=idx)
        for xx,a,v in zip(x+offset,aa,vals):axes[0].text(xx,v+1.4,f"{a['success']}",ha='center',fontsize=9)
    axes[0].set_xticks(x,['原示范','只换动作','只换图像'])
    axes[0].set_ylim(0,85)
    axes[0].set_ylabel('成功率（%）；柱顶为成功数/200')
    axes[0].set_title('部分替换：U/K对示范动作非常敏感')
    axes[0].legend()
    models=['cf_a2','ci_k','ci_l','ci_gl','replay_phase','track_oracle']
    vals=[100*N['tables'][m]['held|none']['rate'] for m in models]
    axes[1].bar(range(len(models)),vals,color=['#4263b5','#ce8720','#159b85','#8854b3','#737c88','#becad9'])
    axes[1].set_xticks(range(len(models)),['U','K','L','GL','阶段回放','真值迁移'],rotation=15)
    axes[1].set_ylim(0,108)
    for x,v,m in zip(range(len(models)),vals,models):axes[1].text(x,v+1.5,str(N['tables'][m]['held|none']['success']),ha='center')
    axes[1].set_title('原布局：简单回放本身就能成功144/200')
    title(fig,'原布局成功与模态敏感性都不能单独证明通用ICL','替换实验只测U/K，不能外推L/GL；动作换错后下降也不能单独证明模型是纯回放。')
    fig.tight_layout()
    save(fig,'06_context_ablations')


def alignment_sensitivity():
    fig,axes=plt.subplots(1,3,figsize=(14,4.2))
    for idx,m in [('L','ci_l'),('GL','ci_gl')]:
        for j,a in enumerate(['phase','time','state','vis']):
            e=N['q3']['alignment_error'][m+'|'+a]
            xx=j+(-.17 if idx=='L' else .17)
            axes[0].bar(xx,e['median'],width=.32,color=COLORS[idx],label=idx if j==0 else None)
    axes[0].set_xticks(range(4),['phase','time','state','vis'])
    axes[0].set_ylabel('相对事后DTW的误差中位数（步）')
    axes[0].set_title('对齐误差：state较小')
    axes[0].legend()
    for ax,metric,lab in zip(axes[1:],['held|none','held|shift10'],['原布局','移动10cm']):
        for idx,m in [('L','ci_l'),('GL','ci_gl')]:
            vals=[N['tables'][m][metric]['rate']*100]
            vals += [N['q3']['vs_phase'][m][a][metric]['success_a']/2 for a in ['time','state','vis']]
            ax.plot(range(4),vals,'o-',color=COLORS[idx],label=idx,lw=2)
            for j,v in enumerate(vals):ax.annotate(f'{v:g}',(j,v),xytext=(0,7 if idx=='GL' else -14),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xticks(range(4),['phase','time','state','vis'])
        ax.set_ylim(15,77)
        ax.set_ylabel('成功率（%）')
        ax.set_title(lab+'：成功率未随误差一致改善')
        ax.legend()
    title(fig,'对齐更近，不等于控制更成功','所有L/GL均用phase训练，其他信号仅在推理替换；DTW含绝对末端位置，是诊断参照而非语义真值。')
    fig.tight_layout()
    save(fig,'07_alignment_sensitivity')


def cost_and_loss():
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    for i,(m,idx) in enumerate([('ci_k','K'),('ci_l','L'),('ci_gl','GL')]):
        a=N['latency'][m]
        v=a['infer_ms_median']
        axes[0].bar(i,v,color=COLORS[idx],label='总推理中位数' if i==0 else None)
        c=a['cache_ms_median']
        if c is not None:axes[0].bar(i,c,facecolor='none',edgecolor='#243b53',hatch='///',label='重算缓存中位数（单独统计）' if idx=='L' else None)
        axes[0].text(i,v+12,f'{v:.0f} ms',ha='center')
    axes[0].set_xticks([0,1,2],['K 静态','L 动态','GL 动态'])
    axes[0].set_ylim(0,700)
    axes[0].set_ylabel('每次推理耗时（ms）')
    axes[0].set_title('动态窗口每次重算示范KV，成本上升')
    axes[0].legend(fontsize=8)
    for m,idx in [('cf_a2','U'),('ci_k','K'),('ci_l','L'),('ci_gl','GL')]:
        a=(N['training'] if m in N['training'] else N['training_reference'])[m]
        z=np.asarray(a['losses'])
        # Non-overlapping groups of ten logging points for a legible trend; no checkpoint selection.
        count=len(z)//10
        zz=z[:count*10].reshape(count,10,2).mean(1)
        axes[1].plot(zz[:,0],zz[:,1],color=COLORS[idx],label=idx,lw=1.7)
    axes[1].set_yscale('log')
    axes[1].set_xlabel('训练步数')
    axes[1].set_ylabel('flow matching loss（对数轴）')
    axes[1].set_title('loss下降，不能替代留出闭环成功率')
    axes[1].legend()
    title(fig,'成本与拟合：更多动态计算，没有换来当前测试上的收益','延迟来自每卡3进程评测，排除每试验首查询；缓存/总耗时中位数不具有严格可加性，不是机器人Hz。')
    fig.tight_layout()
    save(fig,'08_cost_and_loss')


def demo_data(episode=814):
    folder=ROOT/'contextflow_pi05/data/libero4'
    for task in sorted(folder.glob('task_*')):
        sm=read(task/'summary.json')
        if episode in sm['src_episodes']:
            eps=sorted(task.glob('ep_*'))
            ep=eps[sm['src_episodes'].index(episode)]
            return {'folder':ep,'actions':np.load(ep/'actions.npy',mmap_mode='r'),
                    'state':np.load(ep/'state.npy',mmap_mode='r'),
                    'images':np.load(ep/'top_image.npy',mmap_mode='r')}
    raise KeyError(episode)


def sampling_figure(demo):
    acts,st=demo['actions'],demo['state']
    seg=INDEX.segment_demo(acts,st)
    assert seg.length==175 and seg.bounds==(0,55,161,175)
    fig,axes=plt.subplots(4,1,figsize=(12,6),sharex=True)
    details={}
    for ax,idx in zip(axes,['U','K','L','GL']):
        fi=INDEX.frame_indices(idx,175,j=80,seg=seg)
        si=INDEX.step_indices(idx,175,j=80)
        details[idx]={'raw_image_indices':fi.tolist(),'clipped_image_indices':INDEX.clip(fi,175).tolist(),
                      'step_min':int(si.min()),'step_max':int(si.max()),'step_count':len(si),
                      'padding_steps':int(((si<0)|(si>=175)).sum())}
        ax.axvspan(0,54,color='#dce7fa',alpha=.6)
        ax.axvspan(55,160,color='#d9f0e9',alpha=.7)
        ax.axvspan(161,174,color='#f9e8cd',alpha=.8)
        ax.axvspan(-20,-.5,color='#e5e7eb',alpha=.6)
        ax.axvspan(174.5,209,color='#e5e7eb',alpha=.6)
        ax.scatter(si,np.zeros(len(si)),s=13,marker='|',color=COLORS[idx])
        ax.scatter(INDEX.clip(fi,175),np.ones(len(fi))*.45,s=36,color=COLORS[idx],zorder=4)
        for num,x in enumerate(sorted(set(INDEX.clip(fi,175)))):
            level=.63+(.27*(num%2) if idx in ('K','GL') else 0)
            ax.text(x,level,str(x),ha='center',fontsize=8)
            if level>.7:ax.plot([x,x],[.5,level-.03],lw=.5,color=COLORS[idx],alpha=.6)
        for b in [55,161]:ax.axvline(b,color='#c25252',lw=.9,ls='--')
        ax.axvline(80,color='#29384a',ls=':',lw=1)
        ax.set_yticks([0,.45],['状态/动作','图像'])
        ax.set_ylim(-.3,1.15)
        ax.set_ylabel(idx,rotation=0,labelpad=20,fontsize=14,fontweight='bold',color=COLORS[idx])
        ax.text(204,.45,f'{len(fi)}帧 / {len(si)}步',ha='right',fontsize=9)
    axes[-1].set_xlim(-20,209)
    axes[-1].set_xlabel('示范中的步号（本图固定对齐中心 j=80）')
    title(fig,'真实O1示范的取样位置：图像与动作的覆盖范围并不相同','示范814共175步，夹爪第55步合上、第161步张开。L的状态/动作取64—191，末尾17步使用填充。')
    fig.tight_layout()
    save(fig,'09_sampling_timeline')
    fig,axes=plt.subplots(4,12,figsize=(15,6.7))
    for row,idx in enumerate(['U','K','L','GL']):
        fi=details[idx]['clipped_image_indices']
        for col,ax in enumerate(axes[row]):
            if col<len(fi):
                ax.imshow(demo['images'][fi[col]])
                ax.set_title(f'{idx} / 帧{fi[col]}',fontsize=9)
            ax.axis('off')
    title(fig,'这几种索引实际给模型看什么：O1示范，j=80','U/K整回合不变；L只覆盖局部；GL前8帧是全局，后4帧是局部，最终仍压缩为128个示范token。')
    fig.tight_layout(pad=.4)
    save(fig,'10_real_demo_frames')
    return details


def trace_figure(demo):
    examples=[]
    fig,axes=plt.subplots(2,2,figsize=(12,7.1))
    for row,model in enumerate(['ci_l','ci_gl']):
        for col,perturb in enumerate(['none','shift10']):
            r=read(result_path(model,perturb,'O1'))
            t=r['trials'][0]
            z=DIAG.trial_errors(t['retrieval'],demo['state'],t['success'])
            ax=axes[row,col]
            ax.plot(z['t'],z['j'],'o-',ms=3,lw=1.4,color=COLORS['L' if row==0 else 'GL'],label='策略实际选择 j')
            ax.plot(z['t'],z['j_star'],'-',lw=2,color='#c55a52',label='事后DTW参照 j*')
            ax.axhline(55,color='#777',ls='--',lw=.7)
            ax.axhline(161,color='#777',ls='--',lw=.7)
            ax.set_title(f"{'L' if row==0 else 'GL'} / {'原布局' if col==0 else '移动10cm'} / O1 初始状态0 / {'成功' if t['success'] else '失败'}",fontsize=10)
            ax.set_xlabel('当前执行步数 t')
            ax.set_ylabel('选取的示范步号')
            ax.set_ylim(-5,184)
            ax.legend(fontsize=8)
            snap=[{'t':x,'j':y,'j_star':s} for x,y,s in zip(z['t'],z['j'],z['j_star']) if x in [0,40,80,100,120,160,200,240]]
            examples.append({'model':model,'perturb':perturb,'task':'O1','init_state':0,
                             'success':t['success'],'steps':t['steps'],'snapshots':snap,
                             'median_error':float(np.median(z['abs_err'])), 'trace':z,
                             'source':str(result_path(model,perturb,'O1').relative_to(ROOT))})
    title(fig,'固定例子：同一初始状态，窗口确实在更新，但阶段仍可能错配','固定选择O1/初始状态0，不按成败挑选。j*只在回合结束后算，使用绝对末端位置，移动场景下尤其不是语义真值。')
    fig.tight_layout()
    save(fig,'11_alignment_examples')
    return examples


def filmstrip(examples):
    import cv2
    steps=[0,40,80,120,160,200]
    fig,axes=plt.subplots(4,6,figsize=(13.2,10))
    videos=[]
    for row,e in enumerate(examples):
        rp=ROOT/e['source']
        video=rp.parent/'videos'/f"task_07_trial_0_{'success' if e['success'] else 'failure'}.mp4"
        assert video.exists(),video
        cap=cv2.VideoCapture(str(video))
        assert cap.isOpened(),video
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        videos.append({'path':str(video.relative_to(ROOT)),'frames':n})
        z=e['trace']
        for col,t in enumerate(steps):
            ax=axes[row,col]
            if t>=n:
                ax.text(.5,.5,'执行已结束',ha='center',va='center',transform=ax.transAxes,color='#64748b')
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES,t)
                ok,bgr=cap.read()
                assert ok,(video,t)
                ax.imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                k=z['t'].index(t)
                ax.set_title(f"t={t} / j={z['j'][k]}",fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            if col==0:ax.set_ylabel(f"{e['model'].replace('ci_','').upper()}\n{e['perturb']}\n{'成功' if e['success'] else '失败'}",fontsize=10)
        cap.release()
    title(fig,'实际机器人画面：与上一图使用完全相同的四次执行','从已有MP4按执行步号取帧；t是当前执行步，j是该时刻选择的示范步；不把t−j直接解释成语义错误。')
    fig.tight_layout()
    save(fig,'12_rollout_frames')
    return videos


def main():
    checks=audit()
    for fn in [main_scores,per_task,paired_forest,seed_plot,old_position_and_swap,ablations,alignment_sensitivity,cost_and_loss]:fn()
    demo=demo_data()
    details=sampling_figure(demo)
    examples=trace_figure(demo)
    videos=filmstrip(examples)
    # Copy an existing multi-time-point figure without rebuilding or writing the experiment's report.
    src=CI/'outputs/report/figures/index_o1.png'
    shutil.copy2(src,FIG/'original_index_all_times.png')
    MANIFEST[str(src.relative_to(ROOT))]={'bytes':src.stat().st_size,'sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
    for p in [CI/'code/contextflow/ctx_index.py',CI/'code/contextflow/ctx_diag.py',CI/'scripts/ci_stats.py',
              CI/'code/contextflow/policy.py',CI/'GOAL.md',CI/'outputs/report/REPORT.md']:
        b=p.read_bytes()
        MANIFEST[str(p.relative_to(ROOT))]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
    data={'built_utc':datetime.now(timezone.utc).isoformat(),'original_report_utc':N['time_utc'],
          'audit':checks,'sampling_example':details,'fixed_examples':examples,'video_sources':videos,
          'original_numbers':N,'source_manifest':MANIFEST,'new_figures':FIGURES}
    (OUT/'numbers.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    from report_text import render
    text=render(N,data)
    (OUT/'REPORT.md').write_text(text,encoding='utf-8')
    def embed(match):
        alt,path=match.groups()
        p=OUT/path
        return f'![{alt}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})'
    inline=re.sub(r'!\[([^\]]*)\]\((figures/[^)]+\.png)\)',embed,text)
    (OUT/'REPORT_inline.md').write_text(inline,encoding='utf-8')
    targets=re.findall(r'\]\(([^)]+)\)',text)
    missing=[t for t in targets if t != 'checks.json' and not t.startswith(('http:', 'https:', '#')) and not (OUT/t.split('#',1)[0]).resolve().exists()]
    assert not missing,missing
    assert text.count('```')%2==0
    (OUT/'checks.json').write_text(json.dumps({**checks,'broken_links':missing,'figures':len(FIGURES)+1,
        'inline_images':inline.count('data:image/png;base64,'),'real_sampling_source':str(demo['folder']),
        'fixed_example_selection':'O1, initial state 0, L/GL, none/shift10, regardless of outcome'},ensure_ascii=False,indent=2),encoding='utf-8')
    assert all((OUT/t.split('#',1)[0]).resolve().exists() for t in targets if not t.startswith(('http:', 'https:', '#')))
    print(json.dumps({'report':str(OUT/'REPORT.md'),'inline':str(OUT/'REPORT_inline.md'),**checks,
                      'new_figures':len(FIGURES),'all_links_valid':True},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
