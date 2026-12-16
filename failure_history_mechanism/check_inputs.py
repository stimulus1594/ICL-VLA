"""Read-only identity checks, optional partial mode for distributions without model files."""
import argparse
import hashlib
import json
from pathlib import Path
from plan import BASE, require, fingerprint


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(4*1024**2), b""):
            h.update(data)
    return h.hexdigest()


def check(root, hashes):
    for name,h in hashes.items():
        require(sha(root/name) == h, f"source or payload mismatch: {root/name}")
    print("matched", len(hashes), root)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=here.parent)
    p.add_argument("--ll",type=Path)
    p.add_argument("--cf",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--code-only", action="store_true")
    args=p.parse_args()
    expected=json.loads((here/"inputs.json").read_text())
    require(expected["base"]==BASE,"reference commit mismatch")
    check(args.repo, expected["repo"])
    if args.ll:
        check(args.ll, expected["ll"])
    print("protocol", fingerprint())
    if args.code_only:
        print("Code only. Model inputs not checked.")
        return
    require(args.ll and args.cf and args.tokenizer, "specify --ll --cf --tokenizer, or --code-only")
    check(args.cf, expected["cf"])
    require(sha(args.tokenizer)==expected["tokenizer_sha256"], "tokenizer mismatch")
    root=args.ll/"outputs/checkpoints/e51_h/run/9999/params"
    require({f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()} ==
            set(expected["params"]), "parameter file set changed")
    check(root, expected["params"])
    h=hashlib.sha256(json.dumps(expected["params"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    require(h==expected["checkpoint_sha256"],"corrupt parameter manifest")
    print("checkpoint_sha256",h)


if __name__=="__main__":
    main()
