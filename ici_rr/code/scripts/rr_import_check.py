"""ici_rr M0 import check (ici_rr/GOAL.md 7). Prints one JSON record and exits 1 if a check fails.

  client: env -u PYTHONPATH bash -c 'source $RC/env_client.sh; cd $RC; python scripts/rr_import_check.py client'
  server: env -u PYTHONPATH bash -c 'source $RC/env.sh; cd $RC; $RC/envs/vlm/bin/python scripts/rr_import_check.py server'

client (conda_envs/openpi): libero from $SH; iv, libero_icl, layout_eval from $RC/; iv.consts.IV == $RC;
  libero_icl.eval_libero, layout_eval, eicl.cf_colorspace_eval, eicl.libero_subtasks, iv.eval_main import.
server ($RC/envs/vlm): iv.consts.IV == $RC; iv.server from $RC/; vllm, torch, transformers versions
  (importlib.metadata).
Both: no loaded module comes from $IV0 outside $IV0/envs (resolved paths), none from a clone of pa.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import sys

RC = "/high_perf_store3/users/fuhu/zero-wam/ici_rr/code"
IV0 = "/high_perf_store3/users/fuhu/zero-wam/ici_vla"
SH = "/high_perf_store3/evad-autolabeling/fuhu/shared"


def loaded_from() -> dict:
    """Resolved file of every loaded module -> counts by root, and the modules from $IV0 (not envs) or pa."""
    bad, n_rc, n_iv0_envs = [], 0, 0
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if f.startswith(RC + "/") and not f.startswith(RC + "/envs/"):
            n_rc += 1
        if rf.startswith(IV0 + "/envs/"):
            n_iv0_envs += 1
        elif rf.startswith(IV0 + "/") or "/clones/pa/" in rf:
            bad.append((name, rf))
    return {"modules_from_rc_code": n_rc, "modules_from_iv0_envs": n_iv0_envs, "modules_from_iv0_code_or_pa": bad}


def client() -> dict:
    r, ok = {}, True
    for mod in ("libero_icl.eval_libero", "layout_eval", "eicl.cf_colorspace_eval", "eicl.libero_subtasks",
                "iv.eval_main", "iv.client", "libero.libero"):
        try:
            importlib.import_module(mod)
            r[f"import {mod}"] = "ok"
        except Exception as e:  # noqa: BLE001
            r[f"import {mod}"] = f"FAILED {type(e).__name__}: {e}"
            ok = False
    import iv
    import iv.consts
    import iv.eval_main
    import layout_eval
    import libero
    import libero.libero
    import libero_icl

    lib_file = getattr(libero, "__file__", None) or list(libero.__path__)[0]
    r.update({
        "libero.__file__": lib_file, "libero.libero.__file__": libero.libero.__file__,
        "iv.__file__": iv.__file__, "libero_icl.__file__": libero_icl.__file__,
        "layout_eval.__file__": layout_eval.__file__, "iv.consts.IV": str(iv.consts.IV),
        "iv.consts.DATA (resolved)": os.path.realpath(iv.consts.DATA), "iv.eval_main.IV": str(iv.eval_main.IV),
        "layout_eval.VERSION": getattr(layout_eval, "VERSION", None), "sys.executable": sys.executable,
        "sitecustomize": getattr(sys.modules.get("sitecustomize"), "__file__", None),
    })
    checks = {
        "libero under $SH": lib_file.startswith(SH + "/") and libero.libero.__file__.startswith(SH + "/"),
        "iv from $RC": iv.__file__.startswith(RC + "/"),
        "libero_icl from $RC": libero_icl.__file__.startswith(RC + "/"),
        "layout_eval from $RC": layout_eval.__file__.startswith(RC + "/"),
        "iv.consts.IV == $RC": str(iv.consts.IV) == RC,
        "iv.eval_main.IV == $RC": str(iv.eval_main.IV) == RC,
        "imports": ok,
    }
    return r, checks


def server() -> dict:
    import iv
    import iv.consts
    import iv.server

    r = {"iv.consts.IV": str(iv.consts.IV), "iv.__file__": iv.__file__, "iv.server.IV": str(iv.server.IV),
         "iv.consts.MODELS": str(iv.consts.MODELS), "sys.executable": sys.executable, "sys.prefix": sys.prefix}
    vers = {p: md.version(p) for p in ("vllm", "torch", "transformers", "flashinfer-python", "triton")
            if _has(p)}
    r["versions"] = vers
    checks = {
        "iv.consts.IV == $RC": str(iv.consts.IV) == RC,
        "iv from $RC": iv.__file__.startswith(RC + "/"),
        "iv.server.IV == $RC": str(iv.server.IV) == RC,
        "vllm 0.19.1": vers.get("vllm") == "0.19.1",
        "torch 2.10.0": vers.get("torch", "").split("+")[0] == "2.10.0",
        "transformers 5.5.4": vers.get("transformers") == "5.5.4",
    }
    return r, checks


def _has(p: str) -> bool:
    try:
        md.version(p)
        return True
    except md.PackageNotFoundError:
        return False


def main() -> None:
    mode = sys.argv[1]
    r, checks = client() if mode == "client" else server()
    lf = loaded_from()
    r.update(lf)
    checks["no module from $IV0 code or pa"] = not lf["modules_from_iv0_code_or_pa"]
    r["checks"] = checks
    r["ok"] = all(checks.values())
    r["env"] = {k: os.environ.get(k) for k in ("IV", "PYTHONPATH", "LIBERO_CONFIG_PATH", "TMPDIR", "HF_HOME")}
    print(json.dumps({"mode": mode, **r}, indent=1))
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
