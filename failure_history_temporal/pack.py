"""Package only the approved run artifacts locally. No network or checkpoint access."""

from __future__ import annotations
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from protocol import load, jobs, path, require, version
import h20


def pack(out):
    with h20.locked(out):
        require(load(out / "status.json")["stage"] == "complete", "Only pack a completed run")
        require(load(out / "launch.json")["version"] == version(), "version changed")
        checks = load(out / "replicas.json")
        require(len(checks) == 4 and all(x["ok"] for x in checks), "replica mismatch")
        files = [
            out / name
            for name in ("status.json", "launch.json", "replicas.json", "report.md", "val/by_angle.csv")
        ]
        for split in ("val", "test"):
            files.extend(path(out, j) for j in jobs(split))
            files.extend(
                out / split / name
                for name in (
                    "metrics.json",
                    "report.md",
                    "by_task.csv",
                    "trials.csv",
                    "checks.csv",
                    "pairs.csv",
                )
            )
        if (out / "CONCLUSION.md").is_file():
            files.append(out / "CONCLUSION.md")
        else:
            print("CONCLUSION.md is not present; this archive will contain the automatic report only.")
        files.extend(
            p
            for p in sorted((out / "figures").glob("*"))
            if p.is_file() and p.suffix.lower() in (".svg", ".png", ".pdf")
        )
        require(
            all(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(out) for f in files),
            "missing or external file",
        )
        target = out / "temporal_results.zip"
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
            hashes = []
            for f in files:
                data = f.read_bytes()
                name = f.relative_to(out).as_posix()
                hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
                z.writestr(name, data)
            z.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
        with ZipFile(target) as z:
            require(z.testzip() is None, "zip CRC error")
        print(target)


if __name__ == "__main__":
    pack(Path(sys.argv[1]).resolve())
