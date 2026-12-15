"""Resolve the VLM environment against the Volcengine mirror and fetch, one at a time, the packages the mirror lacks
(or has only in too old versions) from pypi.org into $IV/.cache/wheels (UV_FIND_LINKS), sha256 checked against
pypi.org's JSON API. Loops `uv pip install --dry-run` until it resolves (GOAL.md 1.4: the mirror is fast, pypi.org
through the proxy is slow, so only the missing wheels come from pypi.org).

  python3 scripts/fill_wheels.py <the requirement strings of install_vlm_env.sh>
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.request

IV = "/high_perf_store3/users/fuhu/zero-wam/ici_vla"
WHEELS = f"{IV}/.cache/wheels"
UV = f"{IV}/envs/tools/bin/uv"
PY = f"{IV}/envs/vlm/bin/python"
PATTERNS = [
    re.compile(r"only ([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?(?:<=|==)[^ ]+ is available and .*? depends on "
               r"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?(>=|==|>)([0-9][^ ,]*)"),
    re.compile(r"Because ([A-Za-z0-9_.\-]+) was not found in the package registry"),
    re.compile(r"there is no version of ([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?(==|>=)([0-9][^ ,]*)"),
]


def pick_wheel(name: str, minimum: str | None) -> dict:
    from packaging.version import Version

    d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=120))
    vs = sorted((v for v, files in d["releases"].items() if files and not Version(v).is_prerelease), key=Version)
    if minimum:
        vs = [v for v in vs if Version(v) >= Version(minimum)]
    for v in reversed(vs):
        files = d["releases"][v]
        for want in ("cp311-cp311-manylinux", "cp311-abi3-manylinux", "cp38-abi3-manylinux", "cp39-abi3-manylinux",
                     "py3-none-manylinux", "py3-none-any", "py2.py3-none-any"):
            for f in files:
                fn = f["filename"]
                if fn.endswith(".whl") and want in fn and ("x86_64" in fn or "any" in fn):
                    return {"version": v, "filename": fn, "url": f["url"], "sha256": f["digests"]["sha256"],
                            "size": f["size"]}
    raise RuntimeError(f"no wheel for {name}>={minimum}")


def main() -> None:
    reqs = sys.argv[1:]
    env = dict(os.environ, UV_INDEX_URL="https://mirrors.ivolces.com/pypi/simple/", UV_INDEX_STRATEGY="first-index",
               UV_FIND_LINKS=WHEELS, UV_PYTHON_PREFERENCE="only-managed", UV_HTTP_TIMEOUT="300")
    env.pop("UV_EXTRA_INDEX_URL", None)
    fetched = []
    for it in range(40):
        r = subprocess.run([UV, "pip", "install", "--dry-run", "--python", PY, *reqs], env=env, capture_output=True,
                           text=True)
        out = r.stdout + r.stderr
        if r.returncode == 0:
            print(f"resolves after fetching {fetched}")
            return
        name = minimum = None
        for pat in PATTERNS:
            m = pat.search(out)
            if m:
                if pat is PATTERNS[0]:
                    name, minimum = m.group(2), m.group(4)
                elif pat is PATTERNS[1]:
                    name = m.group(1)
                else:
                    name, minimum = m.group(1), m.group(3)
                break
        if name is None:
            print(out[-3000:])
            raise SystemExit("cannot parse the resolver error")
        w = pick_wheel(name, minimum)
        print(f"[{it}] {name} >= {minimum}: fetching {w['filename']} ({w['size'] / 1e6:.1f} MB)", flush=True)
        n = max(1, min(24, w["size"] // 2_000_000))
        subprocess.run(["bash", f"{IV}/scripts/fetch_wheel.sh", w["url"], w["sha256"], str(n)], check=True)
        fetched.append(w["filename"])
    raise SystemExit("too many rounds")


if __name__ == "__main__":
    main()
