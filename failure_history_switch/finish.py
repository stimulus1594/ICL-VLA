"""Rebuild tables and optionally bundle a verified run, locally."""

import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from protocol import jobs, load, path, require
from analyze import report
import h20


def finish(out, pack=False):
    out = out.resolve()
    with h20.locked(out):
        split = load(out / "launch.json")["cohort"]
        report(out, split)
        if not pack:
            return
        require(load(out / "status.json")["stage"] == "complete", "Cannot pack incomplete run")
        files = [out / "launch.json", out / "status.json"]
        files.extend(path(out, j) for j in jobs(split))
        if split == "test":
            files.append(out / "replicas.json")
        files.extend(
            out / split / name
            for name in (
                "report.md",
                "metrics.json",
                "queries.csv",
                "by_task.csv",
                "checks.csv",
                "pairs.csv",
                "paired_traces.csv",
                "trace_stats.csv",
            )
        )
        if (out / "CONCLUSION.md").is_file():
            files.append(out / "CONCLUSION.md")
        files.extend(
            p
            for p in sorted((out / "figures").glob("*"))
            if p.is_file() and p.suffix.lower() in (".png", ".pdf", ".svg")
        )
        require(
            all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(out) for p in files),
            "missing or external artifact",
        )
        target = out / f"switch_{split}_results.zip"
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
            hashes = []
            for p in files:
                raw = p.read_bytes()
                name = p.relative_to(out).as_posix()
                hashes.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
                z.writestr(name, raw)
            z.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
        with ZipFile(target) as z:
            require(z.testzip() is None, "bad CRC")
        print(target)


if __name__ == "__main__":
    finish(Path(sys.argv[2]).resolve(), sys.argv[1] == "pack")
