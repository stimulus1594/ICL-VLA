"""Launch one independent process per (task, angle); serialize cells within each GPU."""

from __future__ import annotations

import collections
import datetime
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from protocol import HERE, PREV, jobs, load, path, require, save_json, version
import h20


def mapping(env, detected=()):
    # Only reuse the verified map if this is the very same set of eight physical devices.
    devices = h20.devices(env)
    if env.get("FH_EGL_IDS") or not (PREV / "selected_mapping.json").exists():
        return devices
    old = sorted(load(PREV / "selected_mapping.json"), key=lambda x: x["slot"])
    ids = {a["cuda_uuid"] for a in old}
    visible = {g for g, _ in devices}
    same = visible == ids or (visible == set("01234567") and set(detected) == ids and len(detected) == 8)
    if len(ids) == 8 and same:
        return [(a["cuda_uuid"], str(a["egl"])) for a in old]
    return devices


def get_devices():
    try:
        devs = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        devs = []
    return mapping(os.environ, devs)


def show_plan(devs):
    for i, (cuda, egl) in enumerate(devs):
        fields = [
            " ".join(f"{key}/{th}/{stage}" for key, th, stage in jobs(split)[i::8])
            for split in ("test", "mirror")
        ]
        print(
            f"{i}  CUDA {cuda}  EGL {egl}   main {fields[0]}   optional mirror {fields[1] or '-'}",
            flush=True,
        )


def state(out, stage, **fields):
    save_json(
        out / "status.json",
        dict(
            stage=stage,
            pid=os.getpid(),
            host=socket.gethostname(),
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **fields,
        ),
    )


def show_status(out):
    if (out / "status.json").is_file():
        print((out / "status.json").read_text())
    for split in [load(out / "launch.json")["cohort"]] if (out / "launch.json").exists() else ["test"]:
        done = sum(path(out, x).is_file() for x in jobs(split))
        print(split, done, "/", len(jobs(split)), "files")
        for job in jobs(split):
            f = path(out, job)
            log = out / "logs" / (job[2] + "_" + f.stem + ".log")
            if not f.exists() and log.is_file():
                print(log.name, log.read_text(errors="replace").strip().split("\n")[-1][-160:])


def run_split(out, split, devices, fd):
    waiting = [collections.deque(jobs(split)[i::8]) for i in range(8)]
    running = {}
    failed = []
    try:
        while any(waiting) or running:
            for i, (cuda, egl) in enumerate(devices):
                if i in running:
                    proc, job = running[i]
                    if proc.poll() is None:
                        continue
                    running.pop(i)
                    if proc.returncode or not path(out, job).exists():
                        failed.append(job)
                        waiting[i].clear()
                        print("Failed", job, "slot", i, flush=True)
                    else:
                        print("Finished", job, flush=True)
                if not waiting[i]:
                    continue
                job = waiting[i].popleft()
                key, angle, phase = job
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=cuda,
                    MUJOCO_EGL_DEVICE_ID=egl,
                    MUJOCO_GL="egl",
                    PYOPENGL_PLATFORM="egl",
                    PYTHONUNBUFFERED="1",
                )
                argv = [sys.executable, str(HERE / "worker.py"), key, str(angle), phase, str(out)]
                log = out / "logs" / (phase + "_" + path(out, job).stem + ".log")
                with log.open("a") as f:
                    print(time.asctime(), job, cuda, egl, file=f, flush=True)
                    p = subprocess.Popen(
                        argv, env=env, stdout=f, stderr=subprocess.STDOUT, pass_fds=(fd,)
                    )
                print("Started", job, "slot", i, "pid", p.pid, flush=True)
                running[i] = (p, job)
            if running:
                time.sleep(1)
        require(not failed, f"Failed jobs: {failed}, see {out / 'logs'}")
    finally:
        for p, _ in running.values():
            if p.poll() is None:
                p.terminate()
        for p, _ in running.values():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def main(mode, out):
    if mode == "status":
        return show_status(out)
    devices = get_devices()
    show_plan(devices)
    if mode == "plan":
        return
    require(mode in ("h20", "mirror", "check8"), "mode")
    from analyze import report

    manifest = dict(
        version=version(),
        host=socket.gethostname(),
        ll=os.environ["LL_ROOT"],
        devices=[list(p) for p in devices],
        cohort="mirror" if mode == "mirror" else "test",
        jobs={k: [list(t) for t in jobs(k)] for k in ("test", "mirror")},
    )

    def term(*_):
        raise SystemExit(143)

    with h20.locked(out) as fd:
        signal.signal(signal.SIGTERM, term)
        mfile = out / "launch.json"
        if mfile.exists() and mode == "check8":
            require(False, "Use a new FHS_OUT for a separate preflight; an existing run has a manifest.")
        if mfile.exists():
            require(
                load(mfile) == manifest,
                "Host, version, device order or path changed. Set a fresh FHS_OUT.",
            )
        else:
            require(
                not any(path(out, j).exists() for j in jobs("test") + jobs("mirror")), "Foreign results"
            )
        try:
            state(out, "preflight")
            subprocess.run([sys.executable, str(HERE / "test_switch.py"), "-v"], check=True)
            subprocess.run([sys.executable, str(HERE / "check_masks.py")], check=True)
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=devices[0][0], MUJOCO_EGL_DEVICE_ID=devices[0][1]
            )
            subprocess.run(
                [sys.executable, str(PREV / "experiment.py"), "check", str(out)], env=env, check=True
            )
            checks = [dict(slot=i, cuda=c, egl=e) for i, (c, e) in enumerate(devices)]
            h20.run_wave(out, checks, fd, render=True)
            if mode == "check8":
                state(out, "preflight_ok")
                return
            save_json(mfile, manifest)
            split = "mirror" if mode == "mirror" else "test"
            state(out, split)
            run_split(out, split, devices, fd)
            state(out, "scoring")
            report(out, split)
            state(out, "complete")
        except BaseException as exc:
            state(out, "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())
