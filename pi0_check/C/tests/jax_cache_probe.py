"""Probe (pi0_check/C, M1): does an executable loaded from JAX's persistent compilation cache compute the same as a fresh
compile? Each function runs fresh (cache written), then after jax.clear_caches() again (loaded from the cache). Run:
  source pi0_check/C/env.sh; JAX_PLATFORMS=cpu python pi0_check/C/tests/jax_cache_probe.py   (or on one GPU)"""
import os, sys, tempfile
import jax, jax.numpy as jnp, numpy as np
d = tempfile.mkdtemp(dir=os.environ["TMPDIR"])
jax.config.update("jax_compilation_cache_dir", d)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
print("backend", jax.default_backend(), jax.devices()[0], "cache", d)
key = jax.random.key(5)
fns = {
  "normal": lambda k: jax.random.normal(k, (4, 50, 32)),
  "split_normal": lambda k: jax.random.normal(jax.random.split(k, 3)[1], (4, 50, 32)),
  "beta": lambda k: jax.random.beta(k, 1.5, 1, (4,)),
  "uniform": lambda k: jax.random.uniform(k, (1000,)),
  "fold_split": lambda k: jax.random.uniform(jax.random.split(jax.random.fold_in(k, 1), 4)[2], (8,)),
}
bad = 0
for name, f in fns.items():
    a = np.asarray(jax.jit(f)(key))
    jax.clear_caches()
    b = np.asarray(jax.jit(f)(key))
    eager = np.asarray(f(key))
    same = np.array_equal(a, b)
    bad += not same
    print(f"{name:14s} fresh==cached {same}  fresh==eager {np.array_equal(a, eager)}  cached==eager {np.array_equal(b, eager)}  max|fresh-cached| {np.abs(a-b).max():.3e}")
print("files in cache:", len(os.listdir(d)))
