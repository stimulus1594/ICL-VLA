"""Started by every Python process of the cappro environment (cappro/env.sh puts this directory on PYTHONPATH).

Keeps the read-only conda env read-only (cappro GOAL.md 2): numpydantic/__init__.py calls
numpydantic.meta.update_ndarray_stub() on import, which rewrites numpydantic/ndarray.pyi (a type stub for editors)
inside site-packages. openpi.shared.normalize imports numpydantic, so every openpi process would write into
conda_envs. A stand-in numpydantic.meta whose update_ndarray_stub does nothing is registered before numpydantic is
imported; numpydantic uses nothing else from that module.
"""

import sys
import types

if "numpydantic.meta" not in sys.modules:
    _meta = types.ModuleType("numpydantic.meta", "cappro stand-in: skips the import-time rewrite of ndarray.pyi")
    _meta.update_ndarray_stub = lambda: None
    sys.modules["numpydantic.meta"] = _meta
