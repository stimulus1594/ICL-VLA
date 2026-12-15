"""M0 (GOAL.md sections 2 and 12): host, GPUs, processes, versions -> outputs/m0/host.json. Run with env.sh sourced."""
import json, os, platform, socket, subprocess, sys, time

PSR = os.environ["PSR"]


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR {e}"


def py_versions(py, mods):
    code = ("import importlib, json, sys\nout={'python': sys.version.split()[0]}\n"
            f"for m in {mods!r}:\n"
            "    try:\n        mod=importlib.import_module(m); out[m]=getattr(mod,'__version__','?')\n"
            "    except Exception as e:\n        out[m]='ERR '+type(e).__name__\n"
            "print(json.dumps(out))")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu"))
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"error": (r.stdout + r.stderr)[-1500:]}


host = socket.gethostname()
gpus = []
for line in sh("nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,uuid,pci.bus_id "
               "--format=csv,noheader").splitlines():
    i, name, mt, mu, drv, uuid, bus = [x.strip() for x in line.split(",")]
    gpus.append({"index": int(i), "name": name, "memory_total": mt, "memory_used": mu, "driver": drv, "uuid": uuid,
                 "pci_bus_id": bus})
apps = sh("nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader")
out = {
    "time_utc": time.strftime("%F %T", time.gmtime()),
    "hostname": host,
    "designated": "t-20261210171835-5sc59",
    "host_ok": host == "t-20261210171835-5sc59" or host.startswith("t-20261210171835-5sc59-worker"),
    "fqdn": socket.getfqdn(),
    "kernel": platform.release(),
    "cpus": os.cpu_count(),
    "mem": sh("free -g | head -2"),
    "gpus": gpus,
    "num_gpus": len(gpus),
    "cuda_driver": sh("nvidia-smi | grep 'CUDA Version' | sed 's/.*CUDA Version: //' | tr -d '| '"),
    "gpu_compute_apps": apps.splitlines(),
    "processes": sh("ps -eo pid,pgid,user,etime,args --sort=pid | grep -v ' ps -eo' | cut -c1-200").splitlines(),
    "disk": sh(f"df -h {PSR} | tail -1"),
    "psr_writable": os.access(PSR, os.W_OK),
    "readonly_inputs": {k: {"path": v, "exists": os.path.exists(v), "readable": os.access(v, os.R_OK)} for k, v in {
        "CF": f"{os.environ['ZW_ROOT']}/contextflow_pi05", "SH": os.environ["SHARED_ROOT"],
        "BASE": f"{os.environ['SHARED_ROOT']}/models/pi05_base/params",
        "ENC": f"{os.environ['ZW_ROOT']}/ici_vla/outputs/retriever/round_1",
        "ENC_STATS": f"{os.environ['ZW_ROOT']}/ici_vla/data/stats.json",
        "DATA": f"{os.environ['ZW_ROOT']}/contextflow_pi05/data/libero4",
        "RAW": f"{os.environ['SHARED_ROOT']}/datasets/libero_original_hdf5",
        "MANIFEST": f"{os.environ['SHARED_ROOT']}/datasets/libero_official_episode_manifest.jsonl",
        "LABELS": f"{os.environ['ZW_ROOT']}/embodied_icl/outputs/subtasks/libero_raw"}.items()},
    "code": {r: sh(f"git -C {PSR}/{r} rev-parse HEAD") for r in ("code", "openpi", "layout_lib")},
    "versions_jax_env": py_versions(sys.executable, ["jax", "jaxlib", "flax", "optax", "orbax.checkpoint", "numpy",
                                                     "torch", "transformers", "mujoco", "robosuite", "h5py", "PIL"]),
    "versions_rd_env": py_versions(f"{os.environ['ZW_ROOT']}/ici_vla/envs/vlm/bin/python",
                                   ["torch", "transformers", "numpy", "PIL", "websockets", "msgpack", "accelerate"]),
    "jax_env_python": sys.executable,
    "rd_env_python": f"{os.environ['ZW_ROOT']}/ici_vla/envs/vlm/bin/python",
}
os.makedirs(f"{PSR}/outputs/m0", exist_ok=True)
json.dump(out, open(f"{PSR}/outputs/m0/host.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("hostname", "host_ok", "num_gpus", "cuda_driver", "gpu_compute_apps", "code",
                                      "versions_jax_env", "versions_rd_env")}, indent=1))
print([(g["index"], g["name"], g["memory_total"], g["memory_used"]) for g in gpus])
