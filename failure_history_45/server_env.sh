# Sourced by run.sh. Keep caches and the generated LIBERO configuration inside the run.
export ZW_ROOT="${FH_ZW:-/high_perf_store3/users/fuhu/zero-wam}"
export LL_ROOT="$ZW_ROOT/latent_e51/ll"
export CF_ROOT="$ZW_ROOT/contextflow_pi05"
export SHARED_ROOT="${FH_SHARED:-/high_perf_store3/evad-autolabeling/fuhu/shared}"
export LIBERO_ROOT="$SHARED_ROOT/libero/LIBERO"
export ICL_ENV="${FH_ENV:-$ZW_ROOT/conda_envs/openpi}"
export ICL_CODE="$ZW_ROOT/icl/openpi"
export FH_LEROBOT="$SHARED_ROOT/datasets/libero_lerobot"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
if [[ ! -x "$ICL_ENV/bin/python" ]]; then
  echo "OpenPI interpreter not found: $ICL_ENV/bin/python. Set FH_ZW or FH_ENV." >&2
  return 2
fi
export PATH="$ICL_ENV/bin:$PATH"
export PYTHONPATH="$LL_ROOT/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$LIBERO_ROOT:$LL_ROOT/lib:$ZW_ROOT/embodied_icl"
cache="$out/.cache"
export LIBERO_CONFIG_PATH="$cache/libero_config"
export OPENPI_DATA_HOME="$cache/openpi"
export HF_HOME="$cache/hf" HF_DATASETS_CACHE="$cache/hf_datasets" HF_LEROBOT_HOME="$cache/lerobot"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" ICL_ROOT="$cache/icl"
export MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/nv"
export JAX_COMPILATION_CACHE_DIR="$cache/jax" TRITON_CACHE_DIR="$cache/triton"
export NUMBA_CACHE_DIR="$cache/numba" TORCH_HOME="$cache/torch"
mkdir -p "$cache"/{libero_config,openpi/big_vision,hf,hf_datasets,lerobot,tmp,xdg,icl,matplotlib,nv,jax,triton,numba,torch}
python - <<'PY'
from pathlib import Path
import hashlib, json, os, shutil
root=Path(os.environ["ZW_ROOT"])
lib=Path(os.environ["LIBERO_ROOT"])/"libero/libero"
meta=Path(os.environ["FH_LEROBOT"])/"meta"
cfg={name:str(lib/sub) for name,sub in [("benchmark_root","benchmark"),("bddl_files","bddl_files"),
     ("init_states","init_files"),("datasets","datasets"),("assets","assets")]}
required=[Path(v) for k,v in cfg.items() if k!="datasets"]
required.extend([meta/"tasks.jsonl",meta/"episodes.jsonl",root/"embodied_icl/eicl/cf_colorspace_eval.py",
    root/"icl/openpi/src/openpi",root/"icl/openpi/packages/openpi-client/src/openpi_client",
    root/"latent_e51/ll/lib/multi_attempt.py",root/"latent_e51/ll/outputs/checkpoints/e51_h/run/9999/params",
    root/"contextflow_pi05/data/norm_stats.json",root/"contextflow_pi05/data/splits.json",
    root/"contextflow_pi05/data/libero4/suite_map.json"])
missing=[str(p) for p in required if not p.exists()]
tokpath=Path("big_vision/paligemma_tokenizer.model")
candidates=[root/p/".cache/openpi"/tokpath for p in ("pi05_stage_retrieval","ctx_index","icl")]
if os.environ.get("FH_TOKENIZER"):candidates=[Path(os.environ["FH_TOKENIZER"])]
token=next((t for t in candidates if t.is_file() and t.stat().st_size>0),None)
if not token:missing.append("Set FH_TOKENIZER to a local paligemma_tokenizer.model")
if missing:raise SystemExit("Missing server inputs:\n"+"\n".join(missing))
conf=Path(os.environ["LIBERO_CONFIG_PATH"])/"config.yaml"
tmp=conf.with_suffix(f".{os.getpid()}.tmp")
tmp.write_text(json.dumps(cfg,indent=2)+"\n")
tmp.replace(conf)
dest=Path(os.environ["OPENPI_DATA_HOME"])/tokpath
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not dest.exists() or sha(token)!=sha(dest):
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    shutil.copyfile(token,tmp)
    tmp.replace(dest)
print("LIBERO",lib,"tokenizer",token,"sha256",sha(dest))
PY
