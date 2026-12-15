"""Read a specific launcher's live kernel state and append bounded progress observations."""
import ast
import datetime
import json
from pathlib import Path
import re
import sys
from protocol import jobs, load, path

out=Path(sys.argv[1]).resolve()
pid=int((out/'driver.pid').read_text());proc=Path('/proc')/str(pid)
try:
    cmd=(proc/'cmdline').read_text().replace('\0',' ')
    children=(proc/'task'/str(pid)/'children').read_text().split()
except FileNotFoundError:
    cmd='';children=[]
status=load(out/'status.json');items=[]
for job in jobs('test'):
    dest=path(out,job);key,theta,phase=job;log=out/'logs'/(phase+'_'+dest.stem+'.log')
    lines=log.read_text(errors='replace').splitlines() if log.exists() else []
    complete={}
    for line in lines:
        m=re.match(r"^\('(?:goal|object|spatial)\d+', \d+, '(?:test|replica)'\) (\d+) first ([01]) (\{.*\})$",line)
        if m:
            complete[int(m[1])]=dict(first=int(m[2]),arms=ast.literal_eval(m[3]))
    items.append(dict(task=key,phase=phase,file=dest.exists(),n=len(complete),
        first_success=sum(v['first'] for v in complete.values()),
        last_init=max(complete) if complete else None,
        errors=[s for s in lines if 'Error:' in s or 'Traceback ' in s][-2:]))
r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=pid,
    driver_live='launch.py h20' in cmd and str(out) in cmd,children=children,
    stage=status['stage'],stage_utc=status['utc'],jobs=items)
with (out/'observations.jsonl').open('a') as f:
    f.write(json.dumps(r)+'\n')
print(r['utc'],'stage',r['stage'],'driver_live',r['driver_live'],'children',len(children))
for phase,nexpected in [('test',90),('replica',4)]:
    rr=[x for x in items if x['phase']==phase]
    print(phase,'queries',sum(x['n'] for x in rr),'/',nexpected,'files',sum(x['file'] for x in rr),'/',len(rr))
    for x in rr:
        if not x['file'] and (x['n'] or x['errors']):
            print(x)
