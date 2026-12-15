"""Fingerprint immutable inputs before/after evaluation. Never writes to input locations."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def files():
    found = {}
    scopes = {"checkpoint": BASE/"latent_e51/ll/outputs/checkpoints/e51_h/run/9999",
              "previous_45": BASE/"failure_history_45", "previous_temporal": BASE/"failure_history_temporal"}
    for kind, root in scopes.items():
        for p in root.rglob("*"):
            if p.is_file() and ".cache" not in p.parts and "__pycache__" not in p.parts and p.suffix not in (".pid", ".pyc") and p.name!=".h20.lock":
                found[p] = kind
    for root, kind in [(BASE/"latent_e51/ll/lib","eval_source"),(BASE/"latent_e51/ll/code_cf","eval_source"),
                       (BASE/"icl/openpi/src/openpi","openpi_source"),(BASE/"icl/openpi/packages/openpi-client/src","openpi_source"),
                       (BASE/"embodied_icl/eicl","color_source")]:
        for p in root.rglob("*.py"):
            found[p] = kind
    for name in ["contextflow_pi05/data/splits.json","contextflow_pi05/data/norm_stats.json",
                 "contextflow_pi05/data/libero4/suite_map.json","pi05_stage_retrieval/.cache/openpi/big_vision/paligemma_tokenizer.model"]:
        found[BASE/name] = "model_input"
    for name in ("tasks.jsonl","episodes.jsonl","info.json","stats.json"):
        found[Path('/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot/meta')/name] = "shared_metadata"
    return found


def main(after):
    start=time.time();rows=[]
    for p,kind in sorted(files().items()):
        s=p.stat();h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):
                h.update(b)
        rows.append(dict(path=str(p),kind=kind,bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=h.hexdigest()))
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.time()-start,
        counts={k:sum(r['kind']==k for r in rows) for k in sorted({r['kind'] for r in rows})},files=rows)
    target=HERE/'inputs_before.json'
    if after:
        before=json.loads(target.read_text());old={r['path']:r for r in before['files']};new={r['path']:r for r in rows}
        changes=[name for name in sorted(set(old)|set(new)) if old.get(name)!=new.get(name)]
        result.update(unchanged=not changes,changes=changes,file_set_unchanged=set(old)==set(new))
        target=HERE/'runs/switch_v1/inputs_unchanged.json'
    else:
        assert not target.exists(), 'Preserve the existing baseline.'
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
    if after:
        assert result['unchanged'], result['changes']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--after',action='store_true')
    main(p.parse_args().after)
