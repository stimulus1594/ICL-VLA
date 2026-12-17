"""Partitioned D development collection using one frozen A candidate per worker."""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).resolve().parent))
from collect_dev1 import TASKS, UnifiedPolicy, VID, CAND, attempt

def main():
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--source',choices=('human','robot'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--angles',default='0,28,-28');p.add_argument('--inits',default='0,1,2,3,4,5,6,7,8,9');a=p.parse_args()
 jobs=[(task,init,int(z)) for task in TASKS for init in map(int,a.inits.split(',')) for z in a.angles.split(',')]
 jobs=[(task,init,z) for j,(task,init,z) in enumerate(jobs) if j%a.workers==a.slot]
 base=VID/'outputs/checkpoints/vid_a_robot/s42/19999';policy=UnifiedPolicy.load(CAND,base,seed=1222);a.out.mkdir(parents=True,exist_ok=True)
 out=a.out/f'slot_{a.slot}.jsonl';
 with out.open('w') as f:
  for j,(task,init,z) in enumerate(jobs):
   t=time.time();row=attempt(policy,*TASKS[task],init,a.source,z,7);row['worker_slot']=a.slot;f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();print(a.slot,j+1,len(jobs),task,init,z,row['first_success'],row['steps'],round(time.time()-t,1),flush=True)
 print('done',a.slot,len(jobs))
if __name__=='__main__':main()
