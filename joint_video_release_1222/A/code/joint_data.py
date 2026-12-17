"""Whitelisted B+C real-data loader for the joint A trainer.

B rows provide support RGB and robot action targets.  C labels are joined by
the frozen semantic key (suite + suite_task_id + demo rank), never by an
absolute path or arbitrary row order.  D's E51 target keys are deliberately
kept in a separate audit because no exact converted target key exists yet.
"""
from __future__ import annotations
import json, pathlib, os
import numpy as np
import jax.numpy as jnp

def load_jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]

def norm_key(key):
    p=key.split('/')
    if len(p)>=4 and p[0] in ('human','robot'):
        src,suite,task,demo=p[:4]
        if task.startswith('task'):
            task=f"{int(task[4:]):02d}"
        elif task.isdigit():
            task=f"{int(task):02d}"
        if demo.startswith('demo_'):
            rank=demo
        elif demo.startswith('ep_'):
            rank=f"demo_{int(demo[3:]):02d}"
        else: rank=demo
        return f"{src}/{suite}/task{int(task):02d}/{rank}"
    return key

def c_index(labels_path):
    rows=load_jsonl(labels_path)
    return {(norm_key(x['video_key']),x['source'],x['split']):x for x in rows}

def c_labels(row, step, index):
    # Lookup by B's support semantics; target labels are C's aligned target.
    key=norm_key(row['human_key'])
    c=index.get((key,'human',row['split']))
    if c is None:
        return dict(count0=-1,segments=np.full(16,-1,np.int32),active=-1,verbs=np.full(4,-1,np.int32),
                    status=np.full(2,-1,np.float32),angle_vector=np.zeros(2,np.float32),angle_valid=False,matched=False)
    stages=c['target_stages'] if c.get('matched') else []
    count=len(stages)
    active=-1
    for s in stages:
        if int(s['frame_start'])<=int(step)<int(s['frame_end']): active=int(s['index']);break
    names=('grasp','on','in','open','close','turnon','turnoff','other')
    verbs=np.full(4,-1,np.int32)
    for s in stages[:4]: verbs[int(s['index'])]=names.index(s['verb']) if s['verb'] in names else 7
    seg=np.full(16,-1,np.int32)
    # C's timeline is supervision-only. Map uniform query positions to stage.
    timeline=c.get('timeline',[])
    if timeline:
        for j,t in enumerate(np.rint(np.linspace(0,len(timeline)-1,16)).astype(int)):
            if 0<=t<len(timeline): seg[j]=int(timeline[t].get('active',-1))
    return dict(count0=count-1 if count else -1,segments=seg,active=active,verbs=verbs,
                status=np.full(2,-1,np.float32),angle_vector=np.zeros(2,np.float32),angle_valid=False,
                matched=bool(c.get('matched')),alignment_reason=c.get('alignment_reason'))

class JointDataset:
    """Real paired human/robot support samples; only data arrays leave this class."""
    def __init__(self, zw_root, b_manifest, c_labels, transform, *, task_limit=2):
        self.zw=pathlib.Path(zw_root).resolve()
        self.b=__import__('importlib.util').util.spec_from_file_location('b_adapter',pathlib.Path(b_manifest).parent/'code/adapter.py')
        mod=__import__('importlib.util').util.module_from_spec(self.b);self.b.loader.exec_module(mod)
        self.ds=mod.open_dataset(self.zw,b_manifest)
        self.rows=self.ds.rows[:]
        if task_limit:
            tasks=[]
            for r in self.rows:
                if r['task_index'] not in tasks and len(tasks)<task_limit:tasks.append(r['task_index'])
            self.rows=[r for r in self.rows if r['task_index'] in tasks]
        self.c=c_index(c_labels);self.transform=transform
    def __len__(self):return len(self.rows)
    def __getitem__(self,idx):
        r=self.rows[int(idx)]; step=(int(idx)*17)%max(1,int(r['target_length']))
        target=self.ds.target(r['target_key'],step,50)
        cur=self.transform.current(target['top'],target['wrist'],target['state'],'')
        action=self.transform.actions(target['actions'])
        labels=c_labels(r,step,self.c)
        # Duplicate the same target for the human and robot support views.
        h=self.ds.video(r['human_key']);robot=self.ds.video(r['robot_key'])
        return [dict(cur=cur,rgb=h,actions=action,labels=labels,semantic_group=int(r['semantic_group']),source='human'),
                dict(cur=cur,rgb=robot,actions=action,labels=labels,semantic_group=int(r['semantic_group']),source='robot')]

def collate(dataset,indices):
    pairs=[dataset[i] for i in indices];items=[x for pair in pairs for x in pair]
    def merge(vals):
        if isinstance(vals[0],dict): return {k:merge([v[k] for v in vals]) for k in vals[0]}
        return jnp.asarray(np.stack(vals))
    def stack_dict(key):
        vals=[x[key] for x in items]
        return merge(vals)
    cur=stack_dict('cur')
    from contextflow.model import CFObservation
    obs=CFObservation.from_dict({k:cur[k] for k in ('image','image_mask','tokens','token_mask','state') if k in cur})
    labels={k:np.stack([x['labels'][k] for x in items]) for k in ('count0','segments','active','verbs','status','angle_vector','angle_valid')}
    return obs,np.stack([x['rgb'] for x in items]),np.stack([x['actions'] for x in items]),labels,np.asarray([x['semantic_group'] for x in items],np.int32)


class RetryAngleDataset:
    """D's real failure-history supervision without an unproven B scene join.

    The E51 retry manifest has no exact converted RGB/target key shared with B.
    We therefore expose only the causal history and its angle target here.  This
    branch trains the same joint history/angle parameters and never routes a
    D row into the actor's visual action target.
    """
    def __init__(self, zw_root, manifest_path):
        self.zw = pathlib.Path(zw_root).resolve()
        self.manifest_path = pathlib.Path(manifest_path).resolve()
        mod_path = self.manifest_path.parent / 'adapter.py'
        spec = __import__('importlib.util').util.spec_from_file_location('d_adapter_for_a', mod_path)
        mod = __import__('importlib.util').util.module_from_spec(spec); spec.loader.exec_module(mod)
        self.ds = mod.open_dataset(self.zw, self.manifest_path)
        self.items = []
        for i in range(len(self.ds)):
            row = self.ds.row(i)
            prev = self.ds.previous(row['failure_key'])
            cmd = np.asarray(prev['commands'], np.float32)
            st = np.asarray(prev['states'], np.float32)
            # The adapter accepts N or N+1 states; retain the first causal 24
            # transitions and pad the remainder with an explicit validity mask.
            u = np.zeros((24, 7), np.float32)
            q = np.zeros((25, 8), np.float32)
            hm = np.zeros((24,), np.bool_)
            valid_n = min(24, len(cmd), max(0, len(st) - 1))
            if valid_n:
                u[:valid_n] = cmd[:valid_n]
                q[:valid_n + 1] = st[:valid_n + 1]
                hm[:valid_n] = True
            sup = self.ds.supervision(row['failure_key'])
            self.items.append((u, q, hm, np.asarray(sup['angle_vector'], np.float32), bool(sup['angle_valid'])))

    def __len__(self):
        return len(self.items)

    def batch(self, indices):
        xs = [self.items[int(i) % len(self.items)] for i in indices]
        return (jnp.asarray(np.stack([x[0] for x in xs])),
                jnp.asarray(np.stack([x[1] for x in xs])),
                jnp.asarray(np.stack([x[2] for x in xs])),
                jnp.asarray(np.asarray([x[4] for x in xs], np.bool_)),
                jnp.asarray(np.stack([x[3] for x in xs])))
