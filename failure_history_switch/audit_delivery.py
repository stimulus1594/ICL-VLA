"""Final audit of immutable sources, required records and the exact local return package."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

from protocol import HERE,jobs,load,path,require,version


def main(out):
    diag=load(out/'diagnostics.json');require(diag['verified'],'analysis not verified')
    require(diag['prefix_all_exact'] and diag['archive_all_match'],'unresolved prefix/archive discrepancy')
    require(load(out/'inputs_unchanged.json')['unchanged'],'read-only inputs changed')
    require(load(out/'score_rebuild.json')['identical'],'recomputed tables changed')
    status=load(out/'status.json');manifest=load(out/'launch.json')
    require(status['stage']=='complete' and manifest['cohort']=='test','not complete/default cohort')
    require(manifest['version']==version(),'version changed')
    require(not (out/'mirror').exists(),'unexpected mirror results')
    for item in load(HERE/'SOURCE.json')['files']:
        p=HERE.parent/item['path'];require(hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p))
    pid=int((out/'driver.pid').read_text())
    require(not (Path('/proc')/str(pid)/'cmdline').exists(),'launcher still running')
    worker_ids=[int(m[1]) for m in re.finditer(r'^Started .* pid (\d+)$',(out/'driver.log').read_text(),re.M)]
    require(len(worker_ids)==8 and all(not Path(f'/proc/{pid}/cmdline').exists() for pid in worker_ids),'worker count/live processes')
    for i,j in enumerate(jobs('test')):
        d=load(path(out,j));require([d['cuda'],d['egl']]==manifest['devices'][i],'assignment drift')
        lines=(out/'logs'/f'render_{i}.log').read_text().splitlines()
        p=[json.loads(s) for s in lines if s.startswith('{"cuda":')][-1]
        require([p['cuda'],p['egl']]==manifest['devices'][i],'render mapping')
        require((p['frame']['top_sum'],p['frame']['wrist_sum'])==(17989059,18617173),'render reference')
    required={'launch.json','status.json','replicas.json','CONCLUSION.md'}
    required.update(path(out,j).relative_to(out).as_posix() for j in jobs('test'))
    tables=['report.md','metrics.json','queries.csv','by_task.csv','checks.csv','pairs.csv','paired_traces.csv','trace_stats.csv']
    required.update('test/'+name for name in tables)
    plots={'switch_success','switch_pairs','modality_ablation','cross_sampling','post_switch_traces'}
    required.update('figures/'+name+'.'+ext for name in plots for ext in ('png','pdf','svg'))
    for name in required:
        p=out/name;require(p.is_file() and p.stat().st_size>0 and not p.is_symlink(),'missing/empty '+name)
    archive=out/'switch_test_results.zip'
    with ZipFile(archive) as z:
        members=z.namelist();require(len(members)==len(set(members)),'duplicate ZIP members')
        require(set(members)==required|{'SHA256SUMS'},'package manifest mismatch')
        require(z.testzip() is None,'ZIP CRC failure')
        sums={name:sha for sha,name in (line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines())}
        require(set(sums)==required,'hash manifest incomplete')
        for name in required:
            data=z.read(name)
            require(hashlib.sha256(data).hexdigest()==sums[name] and data==(out/name).read_bytes(),'package file mismatch '+name)
        for target in re.findall(r'\]\(([^)]+)\)',z.read('CONCLUSION.md').decode()):
            if not target.startswith(('http://','https://','#')):
                require(target in required,'report link missing '+target)
        require(not any(n.endswith(('.log','.pid','.zip','.pt','.pth','.safetensors','.ckpt')) or '.cache/' in n for n in members),'forbidden package member')
        counts={phase:sum(len(json.loads(z.read(path(out,j).relative_to(out).as_posix()))['trials']) for j in jobs('test') if j[2]==phase) for phase in ('test','replica')}
        require(counts=={'test':90,'replica':4},'packaged query count')
    subprocess.run(['git','diff','--exit-code','--quiet'],check=True)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    (out/'switch_test_results.zip.sha256').write_text(sha+'  switch_test_results.zip\n')
    result=dict(verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),all_m0_m5_verified=True,
        source_commit=load(HERE/'SOURCE.json')['commit'],runtime_version=version(),stage='complete',
        original_source_files_unchanged=12,read_only_input_files=sum(load(out/'inputs_unchanged.json')['counts'].values()),
        all_read_only_inputs_unchanged=True,all_8_workers_exited=True,all_8_reference_renders_exact=True,
        queries=counts,conditions=13,first_failures=diag['first_failures'],policy_executions=diag['primary_policy_executions'],
        pre_switch_pairs=diag['prefix_pairs'],all_pre_switch_pairs_exact=diag['prefix_all_exact'],
        archive_components=diag['archive_components'],archive_all_exact=diag['archive_all_match'],
        cross_device_checks=4,cross_device_all_exact=all(r['exact'] for r in diag['replicas']),
        required_payload_files=len(required),package_members=len(members),package_bytes=archive.stat().st_size,
        package_sha256=sha,all_package_crc_sha256_and_local_bytes_exact=True,all_report_links_present=True,
        no_cache_logs_pid_or_weights_in_package=True,unresolved_engineering_issues=[])
    (out/'COMPLETION_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
