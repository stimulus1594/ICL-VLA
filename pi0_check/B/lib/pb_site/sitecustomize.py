"""Started by every Python process of the pi0_check B environment (pi0_check/B/env.sh puts this directory on PYTHONPATH).

Keeps the conda env read-only. numpydantic/__init__.py calls numpydantic.meta.update_ndarray_stub() on import, which
rewrites numpydantic/ndarray.pyi (a type stub for editors) inside site-packages of conda_envs/openpi; openpi.shared.normalize
imports numpydantic, so every training and evaluation process would write into conda_envs. A stand-in numpydantic.meta
whose update_ndarray_stub does nothing is registered before numpydantic is imported; numpydantic uses nothing else from
that module. Same approach as cappro/code/cappro_site/sitecustomize.py (copied, not imported).
"""

import sys
import types

if "numpydantic.meta" not in sys.modules:
    _meta = types.ModuleType("numpydantic.meta", "pi0_check stand-in: skips the import-time rewrite of ndarray.pyi")
    _meta.update_ndarray_stub = lambda: None
    sys.modules["numpydantic.meta"] = _meta
