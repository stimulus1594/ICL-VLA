from pathlib import Path
import importlib.util, json, numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('d_adapter',HERE/'adapter.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path('/high_perf_store3/users/fuhu/zero-wam')
for name in ('retries-r0','retries-r1'):
 p=HERE.parent/'snap'/name/'retries.jsonl'
 d=m.open_dataset(root,p)
 assert len(d)>0
 r=d.row(0); prev=d.previous(r['failure_key']); sup=d.supervision(r['failure_key']); tgt=d.target(r['target_key'],0,8)
 assert prev['commands'].ndim==2 and prev['commands'].shape[1]==7
 assert prev['states'].ndim==2 and prev['states'].shape[1]==8
 assert tgt['actions'].shape==(8,7) and tgt['step_mask'].shape==(8,)
 assert sup['angle_vector'].shape==(2,) and sup['angle_valid'] is True
 assert 'theta_deg' not in m.MODEL_INPUTS and 'angle_vector' not in m.MODEL_INPUTS
 print(name,len(d),r['pair_key'],prev['commands'].shape,tgt['actions'].shape)
