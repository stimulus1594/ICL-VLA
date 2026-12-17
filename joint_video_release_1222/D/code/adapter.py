"""D adapter for the JV-1222 A loader contract.

Angle supervision is deliberately separate from model inputs. The adapter only
returns RGB/state/history/request fields to the training caller.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
SCHEMA='joint-video-1222-D-retries-v1'
MODEL_INPUTS=('video_key','top','wrist','state','history_commands','history_states','request')
class RetriesDataset:
    def __init__(self, root, manifest):
        self.root=Path(root).resolve(); self.ll=self.root/'latent_e51'/'ll'; self.manifest=Path(manifest).resolve()
        self.rows=[json.loads(x) for x in self.manifest.read_text().splitlines() if x.strip()]
    def __len__(self): return len(self.rows)
    def row(self,i): return self.rows[int(i)]
    def target(self,key,step,horizon):
        r=next(x for x in self.rows if x['target_key']==key or x['pair_key']==key)
        a=np.load(self.ll/r['target_arrays']['actions']['path'],mmap_mode='r')
        s=np.load(self.ll/r['target_arrays']['state']['path'],mmap_mode='r')
        h=np.zeros((horizon,7),np.float32); mask=np.zeros((horizon,),bool)
        q=min(horizon,max(0,len(a)-int(step))); h[:q]=a[int(step):int(step)+q]; mask[:q]=True
        return dict(state=np.asarray(s[int(step)],np.float32),actions=h,step_mask=mask)
    def previous(self,key):
        r=next(x for x in self.rows if x['failure_key']==key or x['pair_key']==key)
        c=np.load(self.ll/r['failure_arrays']['actions']['path'],mmap_mode='r'); s=np.load(self.ll/r['failure_arrays']['state']['path'],mmap_mode='r')
        return dict(commands=np.asarray(c,np.float32),states=np.asarray(s,np.float32),mask=np.ones((len(c),),bool))
    def supervision(self,key):
        r=next(x for x in self.rows if x['failure_key']==key or x['pair_key']==key)
        return dict(angle_vector=np.asarray(r['supervision']['angle_vector'],np.float32),angle_valid=bool(r['supervision']['angle_valid']))
def open_dataset(zw_root,manifest_path): return RetriesDataset(Path(zw_root),manifest_path)
def schema(): return dict(name=SCHEMA,model_inputs=list(MODEL_INPUTS),angle_supervision='separate; excluded from model inputs',supports=('target','previous','supervision'))
