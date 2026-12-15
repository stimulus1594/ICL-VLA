"""Single-node H20 launcher. Each process owns one task and one output file."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from summary import HERE, TASKS, digest, package_id, save_json, save_text, summarize, verify_rows

REPEAT = ("goal07", "spatial04")
JOBS = [(name, False) for name in TASKS] + [(name, True) for name in REPEAT]
REF_FRAME = (17989059, 18617173)  # latent_e51/ll/scripts/m0_egl.sh, before the texture patch
DEFAULT_IDS = "0,1,2,3,4,5,6,7"


def devices(env):
    visible = env.get("CUDA_VISIBLE_DEVICES", DEFAULT_IDS)
    cuda = [x.strip() for x in visible.split(",")]
    egl = [x.strip() for x in env.get("FH_EGL_IDS", DEFAULT_IDS).split(",")]
    if (
        len(cuda) != 8
        or len(set(cuda)) != 8
        or any(not (x.isdigit() or x.startswith("GPU-")) for x in cuda)
    ):
        raise ValueError(
            "Expected eight distinct GPUs in CUDA_VISIBLE_DEVICES. Keep the allocation assigned by the scheduler."
        )
    if len(egl) != 8 or not all(e.isdigit() for e in egl):
        raise ValueError("FH_EGL_IDS needs eight comma-separated EGL indices, in worker order.")
    return list(zip(cuda, egl))


def plan(env):
    return [
        dict(
            slot=i,
            task=key,
            replica=rep,
            indices=[35, 36] if rep else list(range(35, 50)),
            cuda=g,
            egl=e,
            file=("replicas/" if rep else "") + key + ".json",
        )
        for i, ((key, rep), (g, e)) in enumerate(zip(JOBS, devices(env)))
    ]


def probe():
    # A dedicated process keeps the unpatched reference render out of the evaluation process.
    import jax

    devs = jax.local_devices()
    if len(devs) != 1 or devs[0].platform not in ("gpu", "cuda"):
        raise RuntimeError(f"Expected exactly one visible JAX GPU, found {devs}")
    from contextflow.render_check import render_one

    r = render_one()
    print(
        json.dumps(
            dict(
                cuda=os.environ["CUDA_VISIBLE_DEVICES"],
                egl=os.environ["MUJOCO_EGL_DEVICE_ID"],
                gpu=devs[0].device_kind,
                jax=jax.__version__,
                frame=r,
            )
        ),
        flush=True,
    )
    if (r["top_sum"], r["wrist_sum"]) != REF_FRAME:
        raise RuntimeError(
            "EGL reference image mismatch. Check the EGL mapping and rendering environment."
        )


@contextlib.contextmanager
def locked(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".h20.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An H20 launcher already owns {out}") from exc
        yield lock.fileno()


def mark(out, phase, **info):
    save_json(
        out / "status.json",
        dict(
            phase=phase,
            time=dt.datetime.now(dt.timezone.utc).isoformat(),
            host=socket.gethostname(),
            pid=os.getpid(),
            version=package_id(),
            **info,
        ),
    )


def show_status(out):
    s = out / "status.json"
    print(s.read_text() if s.exists() else "No launch record here.")
    for name, rep in JOBS:
        prefix = ("replicas/" if rep else "") + name
        f = out / (prefix + ".json")
        log = out / "logs" / (prefix.replace("/", "_") + ".log")
        if f.exists():
            print(prefix, "file present")
        elif log.exists():
            print(prefix, log.read_text(errors="replace").strip().split("\n")[-1][-180:])
        else:
            print(prefix, "pending")


def run_wave(out, jobs, fd, *, render=False):
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    running = {}
    failed = []
    try:
        for j in jobs:
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=j["cuda"],
                MUJOCO_EGL_DEVICE_ID=j["egl"],
                MUJOCO_GL="egl",
                PYOPENGL_PLATFORM="egl",
                PYTHONUNBUFFERED="1",
            )
            if render:
                label = f"render_{j['slot']}"
                cmd = [sys.executable, str(HERE / "h20.py"), "_probe"]
            else:
                label = ("replicas_" if j["replica"] else "") + j["task"]
                cmd = [sys.executable, str(HERE / "experiment.py"), j["task"], str(out)]
                if j["replica"]:
                    cmd.append("--replica")
            with (logs / (label + ".log")).open("a") as log:
                print(dt.datetime.now(dt.timezone.utc).isoformat(), j, file=log, flush=True)
                proc = subprocess.Popen(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(fd,)
                )
                running[label] = proc
                print(
                    f"slot {j['slot']} CUDA {j['cuda']} EGL {j['egl']} {label} pid {proc.pid}",
                    flush=True,
                )
        while running:
            for label, p in list(running.items()):
                code = p.poll()
                if code is None:
                    continue
                print(f"{label} exit {code}", flush=True)
                del running[label]
                if code:
                    failed.append(label)
            if running:
                time.sleep(1)
        if failed:
            raise RuntimeError(f"Failed jobs {failed}. See {logs}. Completed files are preserved.")
    finally:
        for proc in running.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in running.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def fingerprint(row):
    return dict(
        first=digest(row["first"]),
        branches={k: digest(a) for k, a in row["arms"].items()},
        commands=row.get("commands_sha256"),
        same=row.get("same_state_sha256"),
        opposite=row.get("opposite_state_sha256"),
        actions={k: a["first5_cmd_xy"] for k, a in row["arms"].items()},
    )


def score(out):
    data = {}
    pairs = []
    manifest = json.loads((out / "launch.json").read_text())
    if manifest["version"] != package_id() or len(manifest["jobs"]) != len(JOBS):
        raise ValueError("Launch signature or job count mismatch")
    for (key, rep), job in zip(JOBS, manifest["jobs"]):
        path = (out / "replicas" if rep else out) / (key + ".json")
        d = json.loads(path.read_text())
        verify_rows(d, replica=rep)
        if (
            d["task"] != key
            or (job["task"], job["replica"]) != (key, rep)
            or (d["cuda"], d["egl"]) != (job["cuda"], job["egl"])
        ):
            raise ValueError(f"Wrong output label or device in {path}")
        if not rep:
            data[key] = d
            continue
        primary = data[key]
        if any(d[k] != primary[k] for k in ("checkpoint", "code", "version")):
            raise ValueError(f"Replica metadata mismatch for {key}")
        for ref, other in zip(primary["trials"][:2], d["trials"]):
            p, q = fingerprint(ref), fingerprint(other)
            pairs.append(
                dict(
                    task=key,
                    init=ref["init"],
                    cuda=[primary["cuda"], d["cuda"]],
                    different_cuda=primary["cuda"] != d["cuda"],
                    mismatches=[k for k in p if p[k] != q[k]],
                )
            )
    clean = all(p["different_cuda"] and not p["mismatches"] for p in pairs)
    save_json(out / "replica_check.json", dict(ok=clean, counts_in_main=False, checks=pairs))
    summarize(out)
    report = out / "report.md"
    note = (
        "4 个初态在不同 CUDA 槽位复跑一致，均未计入主表。"
        if clean
        else "**复跑校验未通过。结果只用于排查，见 replica_check.json。**"
    )
    save_text(report, report.read_text() + "\n## 跨卡复跑\n\n" + note + "\n")
    print(note, flush=True)
    if not clean:
        raise RuntimeError(
            "Cross-device check failed. Keep the original run and inspect replica_check.json."
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "status", "score8", "check8", "h20", "_probe"])
    p.add_argument("out", type=Path, nargs="?", default=HERE / "results8")
    args = p.parse_args()
    out = args.out.resolve()
    if args.mode == "_probe":
        return probe()
    if args.mode == "status":
        return show_status(out)
    if args.mode == "plan":
        for j in plan(os.environ):
            print(json.dumps(j))
        return
    with locked(out) as fd:
        if args.mode == "score8":
            score(out)
            return

        def terminate(*_):
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, terminate)
        ll = Path(os.environ["LL_ROOT"])
        jobs = plan(os.environ)
        manifest = dict(jobs=jobs, host=socket.gethostname(), version=package_id(), ll=str(ll))
        try:
            mark(out, "preflight")
            subprocess.run([sys.executable, str(HERE / "test_cpu.py"), str(ll), "-v"], check=True)
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=jobs[0]["cuda"], MUJOCO_EGL_DEVICE_ID=jobs[0]["egl"]
            )
            subprocess.run(
                [sys.executable, str(HERE / "experiment.py"), "check", str(out)], env=env, check=True
            )
            run_wave(out, jobs, fd, render=True)
            if args.mode == "check8":
                mark(out, "preflight_ok")
                return
            path = out / "launch.json"
            if path.exists() and json.loads(path.read_text()) != manifest:
                raise ValueError("Launch configuration changed. Use a new FH_OUT for a new run.")
            if not path.exists() and any((out / j["file"]).exists() for j in jobs):
                raise RuntimeError("Untracked task outputs in FH_OUT. Choose a new directory.")
            save_json(path, manifest)
            mark(out, "evaluating")
            run_wave(out, jobs, fd)
            mark(out, "validating")
            score(out)
            mark(out, "complete")
        except BaseException as exc:
            mark(out, "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
