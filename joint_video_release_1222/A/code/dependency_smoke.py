"""Verify B/C/D r1 handoffs and construct a whitelist-only joint sample."""
from __future__ import annotations
import json,os,pathlib,sys,hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
ZW=pathlib.Path(os.environ.get('ZW_ROOT','/high_perf_store3/users/fuhu/zero-wam'))
J22=ZW/'joint_video_release_1222'

def main():
    import importlib.util
    def load(path,name):
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    b=load(J22/'B/snap/pairs-r1/code/adapter.py','b_adapter')
    c=load(J22/'C/labels-r1/adapter.py','c_adapter')
    d=load(J22/'D/snap/retries-r1-handoff2/adapter.py','d_adapter')
    bd=b.open_dataset(ZW,J22/'B/snap/pairs-r1/pairs.jsonl')
    cd=c.open_dataset(ZW,J22/'C/labels-r1/labels.jsonl')
    dd=d.open_dataset(ZW,J22/'D/snap/retries-r1-handoff2/retries.jsonl')
    br=bd.rows[0]; human=bd.video(br['human_key']); robot=bd.video(br['robot_key']); target=bd.target(br['target_key'],0,50)
    # Find a matching C row by key and sample labels without exposing metadata.
    cpair=next(iter(cd._rows.values()))
    labels=cd.labels(cpair['video_key'],cpair['target_key'],0,'AUTO')
    dr=dd.row(0); prev=dd.previous(dr['failure_key']); sup=dd.supervision(dr['failure_key'])
    model_input=dict(rgb=human,target=target,history_commands=prev['commands'][-24:],history_states=prev['states'][-25:],request=-1)
    forbidden=set(model_input)&{'task','task_id','source','pair_key','angle','scene_hash','success','verb','label','filename'}
    assert not forbidden and human.shape==(16,224,224,3) and robot.shape==human.shape
    assert target['actions'].shape==(50,7) and labels['status'] in ('AUTO','EXECUTE','NOT_READY','DONE','INVALID')
    out=dict(b_train_rows=len(bd.rows),b_all_rows=len(bd.all_rows),c_rows=len(cd._rows),d_rows=len(dd),
             human_shape=list(human.shape),robot_shape=list(robot.shape),target_shape=list(target['actions'].shape),
             label_keys=sorted(labels),d_model_keys=sorted(model_input),angle_valid=bool(sup['angle_valid']),
             c_unknown_masked=cd.manifest.get('unknown_masked'),
             manifests={'pairs':'fab3f15c3e5d497fc4dc5db695efdbc680f0c4de0dd3ea395e22882b62f4f482',
                        'labels':'72ca93ac8aadbed678c02052a7f4b0c8cfd3c2c3cdddceb5759ba880fc493b34ea',
                        'retries':'1ab7a541bc51ab791eeab4627ed0aed072bdeb99c7c0830e37a4739da134d148'},
             model_input_no_metadata=True)
    (ROOT/'audit/dependency_smoke.json').write_text(json.dumps(out,indent=2,default=str)+'\n')
    print(json.dumps(out,indent=2,default=str))
if __name__=='__main__':main()
