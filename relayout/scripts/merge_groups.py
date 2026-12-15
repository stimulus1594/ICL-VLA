"""Merge group directories (gen_app / gen_mate / gen_shuffle layout) into one directory of symlinks, for configs whose
appearance_dir / shuffle_dir should draw from several kinds of groups (relayout.data.list_appearance reads task_<id>/
summary.json and task_<id>/g<group>/m*_s*/; group ids must not collide). Symlinked task directories of a source (the
Spatial appearance groups that gen_mate --link_spatial links) are linked as a whole.

  python scripts/merge_groups.py OUT SRC1 SRC2 ...
"""

from __future__ import annotations

import json
import pathlib
import sys


def main():
    out = pathlib.Path(sys.argv[1])
    srcs = [pathlib.Path(s) for s in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for src in srcs:
        for tdir in sorted(src.glob("task_*")):
            o = out / tdir.name
            if tdir.is_symlink():  # e.g. Spatial appearance groups linked by gen_mate --link_spatial
                if not o.exists():
                    o.symlink_to(tdir.resolve())
                    report.setdefault(tdir.name, []).append(f"link {tdir.resolve()}")
                continue
            if o.is_symlink():
                raise SystemExit(f"{o} is a link, cannot merge {tdir} into it")
            o.mkdir(exist_ok=True)
            summ = json.loads((tdir / "summary.json").read_text())
            merged = json.loads((o / "summary.json").read_text()) if (o / "summary.json").exists() else {"sources": []}
            merged["sources"].append({"dir": str(tdir.resolve()), "groups": summ.get("groups"),
                                      "num_success": summ.get("num_success"), "mode_kinds": summ.get("mode_kinds")})
            (o / "summary.json").write_text(json.dumps(merged, indent=1))
            n = 0
            for g in sorted(tdir.glob("g*")):
                if not g.is_dir():
                    continue
                link = o / g.name
                if link.exists():
                    raise SystemExit(f"group id collision: {link}")
                link.symlink_to(g.resolve())
                n += 1
            report.setdefault(tdir.name, []).append(f"{n} groups from {tdir}")
    for k, v in report.items():
        print(k, "; ".join(v))


if __name__ == "__main__":
    main()
