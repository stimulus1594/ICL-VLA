"""Immutable on-disk handoffs between four Codex sessions. No remote access."""
from pathlib import Path
import argparse, hashlib, json, os, tempfile, datetime
from plan import OWNERS, fingerprint, require


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):
            h.update(block)
    return h.hexdigest()


def inventory(root,relative):
    # Explicit snapshots only. No arbitrary source directory traversal.
    location=(root/relative).resolve()
    require(location.is_relative_to(root) and location!=root,"outside owner directory")
    require(location.is_dir() and not (root/relative).is_symlink(),"need a snapshot directory")
    result={}
    for path in sorted(location.rglob("*")):
        require(not path.is_symlink(),"snapshot contains symlinks")
        if path.is_file():
            result[path.relative_to(location).as_posix()]=dict(bytes=path.stat().st_size,sha256=sha(path))
    require(result,"empty snapshot")
    return result


def tree_hash(items):
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def verify(root,tag):
    require(Path(tag).name==tag and tag.endswith(".json"),"invalid marker")
    doc=json.loads((root/"exchange"/tag).read_text())
    require(doc["contract"]==fingerprint() and OWNERS[doc["kind"]]==doc["owner"],"contract/owner mismatch")
    require(tag==doc["kind"]+"-"+doc["version"]+".json","marker name mismatch")
    files=inventory((root/doc["owner"]).resolve(),doc["relative"])
    require(files==doc["files"] and tree_hash(files)==doc["tree_sha256"],"snapshot drift")
    return doc


def seal(root,role,kind,version,relative,model=None):
    require(OWNERS[kind]==role,"wrong publishing role")
    require(version and version.replace("-","").replace("_","").isalnum(),"invalid revision")
    path=Path(relative)
    require(not path.is_absolute() and ".." not in path.parts,"relative path under role required")
    items=inventory((root/role).resolve(),path)
    if kind in ("video","index","history","release"):
        require(model and len(model)==64 and all(c in "0123456789abcdef" for c in model),
                "include --model with candidate tree hash")
    doc=dict(kind=kind,owner=role,version=version,relative=path.as_posix(),files=items,
             model=model,tree_sha256=tree_hash(items),contract=fingerprint(),
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dest=root/"exchange"
    dest.mkdir(exist_ok=True,parents=True)
    target=dest/(kind+"-"+version+".json")
    with tempfile.NamedTemporaryFile("w",dir=dest,delete=False) as f:
        json.dump(doc,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    try:
        os.link(f.name,target)  # atomic publish. Never replace another version.
    finally:
        Path(f.name).unlink()
    return doc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("seal","verify"))
    ap.add_argument("args",nargs="+")
    ap.add_argument("--model")
    opt=ap.parse_args()
    root=Path(os.environ["J22_ROOT"]).resolve()
    if opt.mode=="verify": d=verify(root,*opt.args)
    else: d=seal(root,*opt.args,model=opt.model)
    print(d["kind"],d["version"],d["tree_sha256"],len(d["files"]),"files")


if __name__=="__main__": main()
