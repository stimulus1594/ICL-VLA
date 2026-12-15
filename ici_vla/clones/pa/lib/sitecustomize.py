"""Started by every Python process whose PYTHONPATH contains $PA/lib (all env_*.sh of this task).

Keeps the read-only conda env read-only (pi0_check GOAL.md 2): numpydantic/__init__.py calls
numpydantic.meta.update_ndarray_stub() on import, which rewrites numpydantic/ndarray.pyi (a type stub for editors)
inside conda_envs/openpi/.../site-packages. openpi.shared.normalize imports numpydantic, so every openpi process
(server, training, norm stats) would write into conda_envs. A stand-in numpydantic.meta whose update_ndarray_stub does
nothing is registered before numpydantic is imported; numpydantic uses nothing else from that module.
Same guard as cappro/code/cappro_site/sitecustomize.py (copied).
"""

import sys
import types

if "numpydantic.meta" not in sys.modules:
    _meta = types.ModuleType("numpydantic.meta", "pi0_check A stand-in: skips the import-time rewrite of ndarray.pyi")
    _meta.update_ndarray_stub = lambda: None
    sys.modules["numpydantic.meta"] = _meta
