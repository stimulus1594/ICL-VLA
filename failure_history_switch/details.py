"""Read-only requirement-level audit of completed switch records and summary tables."""
from __future__ import annotations
import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics

from analyze import collect, fingerprint
from protocol import CONTROLS,HERE,MAIN,MODES,PREFIX_PAIRS,SWITCH,TASKS,grids,jobs,load,path,require,save_json,token_mask
from summary import digest,save_csv,sensitivity


def paired_count(rows,a,b):
    x=sum(bool(r[a]) and not r[b] for r in rows);y=sum(bool(r[b]) and not r[a] for r in rows)
    p=min(1.,2*sum(math.comb(x+y,k) for k in range(min(x,y)+1))/2**(x+y))
    return dict(n=len(rows),success_A=sum(r[a] for r in rows),success_B=sum(r[b] for r in rows),
                A_wins=x,B_wins=y,delta_pp=round(100*(x-y)/len(rows),3),p_exact_nominal=p)


def main(out):
    require(load(out/'status.json')['stage']=='complete','run not complete')
    meta=load(out/'launch.json');require(meta['cohort']=='test','only default cohort is authorized')
    require(not (out/'mirror').exists(),'unexpected optional cohort')
    for item in load(HERE/'SOURCE.json')['files']:
        p=HERE.parent/item['path'];require(hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p))
    code_names=['lib/multi_attempt.py','lib/latent.py','code_cf/contextflow/history.py','code_cf/contextflow/policy.py',
                'code_cf/libero_icl/common.py','code_cf/contextflow/model.py','code_cf/contextflow/data.py']
    ll=Path(meta['ll']);code={name:hashlib.sha256((ll/name).read_bytes()).hexdigest() for name in code_names}
    for i,j in enumerate(jobs('test')):
        d=load(path(out,j));require(d['code']==code and d['checkpoint']==str(ll/'outputs/checkpoints/e51_h/run/9999'),'source/checkpoint drift')
    data=collect(out,'test');refs=load(HERE/'reference.json')
    samples=set();rows=[];prefix=[];archive=[];post=[];replicas=[];branch_counts={k:0 for k in MAIN}
    for key,block in data.items():
        for r in block:
            ident=(key,r['init']);require(ident not in samples,'duplicate query');samples.add(ident)
            ref=refs[f'{key}-{r["init"]}'];f=r['first'];aa=r['arms']
            archive.append(dict(task=key,initial=r['init'],component='first',matches=digest(f)==ref['first']))
            if not aa:
                continue
            require(r['source_sha256']==ref['source_sha256'],'first history changed')
            for k in CONTROLS:
                archive.append(dict(task=key,initial=r['init'],component=k,matches=digest(aa[k])==ref[k]))
            rows.append(dict(task=key,initial=r['init'],**{k:int(aa[k]['success']) for k in MAIN}))
            for k,a in aa.items():
                branch_counts[k]+=1
                require(a['executed']==a['steps']+int(a['success']),'execution count convention changed')
            for left,right in PREFIX_PAIRS:
                a,b=aa[left],aa[right];early=min(a['executed'],b['executed'])<=SWITCH
                checks=dict(commands=a['commands'][:25]==b['commands'][:25],
                    simulation_state_hashes=a['state_prefix']==b['state_prefix'],
                    query_images_state_hashes=a['query_sha256']==b['query_sha256'],
                    eef_path=a['eef_path'][:26]==b['eef_path'][:26])
                require(all(checks.values()),'pre-switch discrepancy')
                prefix.append(dict(task=key,initial=r['init'],pair=left+'-'+right,**checks,
                    actual_prefix_commands=min(25,len(a['commands'])),state_hash_count=len(a['state_prefix']),
                    query_hash_count=len(a['query_sha256']),early_end=early,
                    executed_left=a['executed'],executed_right=b['executed']))
                av=[sum(x[i] for x in a['commands'][25:30]) for i in (0,1)]
                bv=[sum(x[i] for x in b['commands'][25:30]) for i in (0,1)]
                has5=min(len(a['commands']),len(b['commands']))>=30
                small=has5 and min(math.hypot(*av),math.hypot(*bv))<1e-6
                theta=None
                if has5 and not small:
                    theta=round(abs(math.degrees(math.atan2(av[1]*bv[0]-av[0]*bv[1],av[0]*bv[0]+av[1]*bv[1]))),5)
                gaps={}
                for step in (25,30,40,50,60,70):
                    gaps[f'gap_{step}_mm']=round(1000*math.sqrt(sum((x-y)**2 for x,y in zip(a['eef_path'][step],b['eef_path'][step]))),6) if step<=min(a['executed'],b['executed']) else None
                require(gaps['gap_25_mm'] in (0,None),'path changed before switch')
                post.append(dict(task=key,initial=r['init'],pair=left+'-'+right,eligible_post5=has5,
                    near_zero_post5=bool(small),post_xy_gap_deg=theta,left_success=a['success'],right_success=b['success'],**gaps))
    require(samples=={(k,i) for k in TASKS for i in range(35,50)},'wrong cohort')
    for key in ('goal07','spatial04'):
        mainfile=load(out/'test'/(key+'.json'));other=load(out/'replica'/(key+'.json'))
        require(mainfile['cuda']!=other['cuda'],'replica did not use another CUDA card')
        for a,b in zip(mainfile['trials'][:2],other['trials'],strict=True):
            require(a['init']==b['init'] and fingerprint(a)==fingerprint(b),'cross-device mismatch')
            replicas.append(dict(task=key,initial=a['init'],different_cuda=True,exact=True,
                main_cuda=mainfile['cuda'],replica_cuda=other['cuda']))
    f0=len(rows);require(all(n==f0 for n in branch_counts.values()),'unequal branch denominators')
    metrics=load(out/'test/metrics.json')
    require((metrics['queries'],metrics['first_failures'],metrics['policy_executions'],metrics['pre_switch_checks'])==(90,f0,90+13*f0,2*f0),'metric count')
    csvs={name:list(csv.DictReader((out/'test'/name).open())) for name in ('checks.csv','queries.csv','by_task.csv','pairs.csv','paired_traces.csv','trace_stats.csv')}
    require([len(csvs[k]) for k in csvs]==[90,f0,91,140,2*f0,14],'table row count')
    for t in csvs['paired_traces.csv']:
        actual=next(r for r in post if (r['task'],r['initial'],r['pair'])==(t['task'],int(t['initial']),t['pair']))
        for field in ['post_xy_gap_deg',*[f'gap_{k}_mm' for k in (25,30,40,50,60,70)]]:
            value=None if not t[field] else float(t[field]);require(value==actual[field],'trace statistic discrepancy')
    primary=[]
    for p in metrics['primary']:
        raw=paired_count(rows,p['A'],p['B'])
        for k in ('n','A_wins','B_wins','delta_pp','p_exact_nominal'):require(p[k]==raw[k],'primary statistic discrepancy')
        lo,hi=sensitivity(rows,p['A'],p['B']);require((lo,hi)==(p['lo'],p['hi']),'primary CI discrepancy')
        primary.append(dict(A=p['A'],B=p['B'],**raw,lo=lo,hi=hi,holm=p['holm']))
    monotone=0
    for i,p in enumerate(sorted(primary,key=lambda r:r['p_exact_nominal'])):
        monotone=max(monotone,min(1.,(2-i)*p['p_exact_nominal']));require(p['holm']==monotone,'Holm family mismatch')
    task_primary=[]
    for key in TASKS:
        sub=[r for r in rows if r['task']==key]
        for a,b in PREFIX_PAIRS:
            lo,hi=sensitivity(sub,a,b)
            task_primary.append(dict(task=key,A=a,B=b,**paired_count(sub,a,b),lo=lo,hi=hi))
    for r in metrics['overall']:
        require(r['n']==f0 and r['success']==sum(x[r['arm']] for x in rows),'overall count drift')
    replica_records=[r for key in ('goal07','spatial04') for r in load(out/'replica'/(key+'.json'))['trials']]
    result=dict(verified=True,source_commit=load(HERE/'SOURCE.json')['commit'],runtime_version=meta['version'],
        queries=90,first_success=90-f0,first_failures=f0,conditions=list(MAIN),branch_counts=branch_counts,
        primary_policy_executions=90+13*f0,replica_queries=4,replica_retries=sum(len(r['arms']) for r in replica_records),
        replica_policy_executions=sum(1+len(r['arms']) for r in replica_records),
        prefix_pairs=len(prefix),prefix_all_exact=all(all(r[k] for k in ('commands','simulation_state_hashes','query_images_state_hashes','eef_path')) for r in prefix),
        early_end_pairs=sum(r['early_end'] for r in prefix),archive_components=len(archive),archive_all_match=all(r['matches'] for r in archive),
        primary=primary,task_primary=task_primary,replicas=replicas,
        post5_near_zero={a+'-'+b:sum(r['near_zero_post5'] for r in post if r['pair']==a+'-'+b) for a,b in PREFIX_PAIRS},
        minimum_retry_executed=min(a['executed'] for block in data.values() for r in block for a in r['arms'].values()),
        mode_valid_tokens={k:sum(token_mask(k)) for k in MODES},csv_counts={k:len(v) for k,v in csvs.items()})
    save_csv(out/'pre_switch_audit.csv',prefix);save_csv(out/'archive_comparison.csv',archive)
    save_csv(out/'trace_audit.csv',post);save_json(out/'diagnostics.json',result)
    print('Validated 13 conditions, all prefix commands/states/inputs, outcome statistics, traces and 4 cross-device comparisons.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
