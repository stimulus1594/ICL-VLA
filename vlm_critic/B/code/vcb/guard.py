"""Audit hook that enforces GOAL.md 2 and 5.3 / 5.5 at run time.

  install("train")  training and training-data code: no test query file (<set>_test_seen_* / <set>_test_unseen_*) may be
                    opened, no test prediction of B, nothing of A's outputs (predictions, metrics)
  install("val")    validation inference and scoring: no test prediction of B and nothing of A's outputs (vc.score reads
                    every query file of a set to know its episodes, so query files stay readable)
  install("test")   M4 test inference and scoring: A's predictions and metrics still closed (B looks at A's results only
                    in M5)
  install("m5")     merged report: everything readable

Every opened path is checked by a sys.addaudithook 'open' hook (builtins.open, io.open, os.open and the C-level opens
that report the audit event, e.g. numpy.load through open). A forbidden open raises PermissionError.
"""

from __future__ import annotations

import os
import sys

from vcb import paths as P

_MODE: str | None = None
_TEST_TAGS = ("_test_seen_", "_test_unseen_")
MODES = ("train", "val", "test", "m5")


def forbidden(path: str, mode: str) -> str | None:
    p = os.path.abspath(os.fspath(path))
    base = os.path.basename(p)
    if mode == "m5":
        return None
    if p == P.VA_PREDICTIONS or p.startswith(P.VA_PREDICTIONS + "/") or p.startswith(P.VA_METRICS + "/"):
        return "A's results (only in M5)"
    if mode in ("train", "val") and p.startswith(P.OUTPUTS + "/") and any(t in base for t in _TEST_TAGS):
        return "test predictions"
    if mode == "train" and any(t in base for t in _TEST_TAGS) and base.endswith(".jsonl"):
        return "test query file"
    return None


def _hook(event: str, args) -> None:
    if event != "open" or _MODE is None:
        return
    path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    if isinstance(path, bytes):
        path = path.decode(errors="replace")
    why = forbidden(path, _MODE)
    if why:
        raise PermissionError(f"vcb.guard[{_MODE}]: opening {path} is not allowed ({why})")


def install(mode: str) -> None:
    """Install (or tighten / loosen) the guard for this process."""
    global _MODE
    if mode not in MODES:
        raise ValueError(mode)
    if _MODE is None:
        sys.addaudithook(_hook)
    _MODE = mode


def mode() -> str | None:
    return _MODE
