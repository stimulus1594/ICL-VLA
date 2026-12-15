import hashlib, json, os, sys
import jax, jax.numpy as jnp, numpy as np
k = jax.random.key(0)
x = jax.random.normal(k, (4096, 4096), jnp.float32)
outs = {}
for dt in (jnp.float32, jnp.bfloat16):
    y = x.astype(dt)
    for _ in range(8):
        y = jnp.tanh(y @ y.T / 64.0)
    a = np.asarray(y.astype(jnp.float32))
    outs[str(dt.__name__ if hasattr(dt, '__name__') else dt)] = [hashlib.sha1(a.tobytes()).hexdigest()[:16], float(np.abs(a).sum())]
print("RESULT", os.environ.get("CUDA_VISIBLE_DEVICES"), jax.devices()[0].device_kind, json.dumps(outs), flush=True)
