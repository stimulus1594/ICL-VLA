"""Started by every Python process of the pi05_stage_retrieval environments (pi05_stage_retrieval/env.sh and env_rd.sh put this directory on PYTHONPATH).

1. Keeps the conda env read-only. numpydantic/__init__.py calls numpydantic.meta.update_ndarray_stub() on import, which
   rewrites numpydantic/ndarray.pyi (a type stub for editors) inside site-packages of conda_envs/openpi;
   openpi.shared.normalize imports numpydantic, so every training and evaluation process would write into conda_envs. A
   stand-in numpydantic.meta whose update_ndarray_stub does nothing is registered before numpydantic is imported;
   numpydantic uses nothing else from that module. Same approach as vlm_critic/A/code/va_site/sitecustomize.py (copied,
   not imported).
2. Open audit (pi05_stage_retrieval GOAL.md section 2; copied from ctx_index/code/ci_site at ci_m1), only if PSR_AUDIT_OPEN names a directory (env.sh sets pi05_stage_retrieval/logs/audit): a
   sys.addaudithook hook sees every Python-level open() / os.open(); a file of the old shared directory or of
   ~/.cache/huggingface/lerobot (its path or the path it resolves to), and a file opened for writing outside pi05_stage_retrieval,
   are appended to PSR_AUDIT_OPEN/audit_<host>_<pid>.log (nothing is written while there are no hits). Opens from C
   code that does not go through Python (MuJoCo, XLA) are not seen; scripts/proc_watch.py covers those.
"""

import os
import sys
import types

if "numpydantic.meta" not in sys.modules:
    _meta = types.ModuleType("numpydantic.meta", "pi05_stage_retrieval stand-in: skips the import-time rewrite of ndarray.pyi")
    _meta.update_ndarray_stub = lambda: None
    sys.modules["numpydantic.meta"] = _meta

_AUDIT_DIR = os.environ.get("PSR_AUDIT_OPEN")
if _AUDIT_DIR:
    _FORBIDDEN = ("/high_perf_store3/users/fuhu/shared", "/high_perf_store3/users/fuhu/.cache/huggingface/lerobot")
    _CI = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
    _OK_WRITE = (_CI, "/dev/", "/proc/")
    _WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND
    _busy = [False]

    def _ci_audit(event, args):
        if event != "open" or _busy[0]:
            return
        _busy[0] = True
        try:
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if isinstance(path, int) or path is None:
                return
            p = os.path.abspath(os.fsdecode(path))
            real = os.path.realpath(p)
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
            forbidden = p.startswith(_FORBIDDEN) or real.startswith(_FORBIDDEN)
            outside = write and not (p.startswith(_OK_WRITE) or real.startswith(_OK_WRITE))
            if forbidden or outside:
                import socket

                with open(os.path.join(_AUDIT_DIR, f"audit_{socket.gethostname()}_{os.getpid()}.log"), "a") as f:
                    f.write(f"{'FORBIDDEN' if forbidden else 'WRITE_OUTSIDE'} {'w' if write else 'r'} {p} -> {real} "
                            f"argv={' '.join(sys.argv)[:300]}\n")
        except Exception:  # noqa: BLE001  (the audit must never break the process)
            pass
        finally:
            _busy[0] = False

    sys.addaudithook(_ci_audit)
