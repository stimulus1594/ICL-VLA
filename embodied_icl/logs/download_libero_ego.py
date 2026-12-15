import os, time
os.environ.pop("HF_HUB_OFFLINE", None); os.environ.pop("HF_DATASETS_OFFLINE", None); os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download("LIBERO-Ego/LIBERO-Ego", repo_type="dataset", local_dir="/high_perf_store3/users/fuhu/zero-wam/embodied_icl/data/LIBERO-Ego", max_workers=8)
print("done", p, round(time.time() - t), "s", flush=True)
