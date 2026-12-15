"""CPU-only structural smoke test: actual mask and cache code with small synthetic towers.
No full checkpoint, real images or GPU required.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"


def main():
    from types import SimpleNamespace as NS
    import jax
    import jax.numpy as jnp
    import numpy as np
    from contextflow import history, model
    from openpi.models.pi0 import make_attn_mask
    from worker import build_inputs, make_caches, masked_embedding
    from protocol import MODES, token_mask, require

    # Synthetic features preserve the four token blocks, while the original model
    # constructs the demo mask, attention and positions. Test valid outputs only.
    def comp(x, **kw):
        z = jnp.mean(x.astype(jnp.float32), axis=(1, 2, 3))
        return jnp.broadcast_to(z[:, None, None], (x.shape[0], 32, 4))

    def light_llm(emb, mask, positions):
        x = emb[0]
        prob = jax.nn.softmax(jnp.where(mask, 0.0, -1e12), axis=-1)
        return None, prob @ x + positions[..., None]

    image = lambda x, train=False: (jnp.mean(x, axis=(1, 2))[:, None, :], None)
    fake = NS(
        cfg=NS(demo_siglip=False),
        PaliGemma=NS(img=image, llm=light_llm),
        demo_image_comp=comp,
        demo_action_comp=comp,
        demo_state_comp=comp,
    )
    new_embed = masked_embedding(model.ContextFlow.embed_demo)
    fake.embed_demo = lambda obs: new_embed(fake, obs)
    p = history.HistoryPolicy.__new__(history.HistoryPolicy)
    p._rng = jax.random.key(10)
    p.mc = NS(demo_steps=128, demo_frames=8, num_queries=32)
    p.norm_stats = {
        k: {"q01": -np.ones(n, np.float32), "q99": np.ones(n, np.float32)}
        for k, n in [("state", 8), ("actions", 7)]
    }
    p._demo_cache = jax.jit(lambda obs: model.ContextFlow.demo_cache(fake, obs))
    rng = np.random.default_rng(33)
    raw = dict(
        top=rng.integers(0, 256, (220, 4, 4, 3), dtype=np.uint8),
        wrist=rng.integers(0, 256, (220, 4, 4, 3), dtype=np.uint8),
        state=rng.normal(size=(220, 8)),
        actions=rng.normal(size=(220, 7)),
        attempt=1,
        branch=None,
        success=False,
    )
    saved = make_caches(p, raw, MODES)
    p.set_history_arrays([raw])
    np.testing.assert_array_equal(p.cache[0], saved["F"][0])
    sparse = {
        k: raw[k][np.rint(np.linspace(0, 219, 25)).astype(int)]
        for k in ("top", "wrist", "state", "actions")
    }
    p.set_context_arrays(sparse)
    np.testing.assert_array_equal(p.cache[0], saved["P"][0])
    inputs = build_inputs(raw, history, p.norm_stats, MODES)
    for mix, visual, vectors in (("X1", "F", "P"), ("X2", "P", "F")):
        for name in ("demo_state", "demo_actions"):
            np.testing.assert_array_equal(inputs[mix][name], inputs[vectors][name])
        for name, value in inputs[mix]["demo_images"].items():
            np.testing.assert_array_equal(value, inputs[visual]["demo_images"][name])
    p._set_context(dict(inputs["F"], demo_mask=np.ones(128, bool)), {})
    np.testing.assert_array_equal(p.cache[0], saved["F"][0])
    for code in ("V", "Q", "U", "VQ", "VU", "QU"):
        d = inputs[code].copy()
        if "V" not in code:
            d["demo_images"] = {k: 255 - v for k, v in d["demo_images"].items()}
        if "Q" not in code:
            d["demo_state"] = d["demo_state"] + 100.0
        if "U" not in code:
            d["demo_actions"] = d["demo_actions"] - 100.0
        active = np.array(token_mask(code))
        attn = np.asarray(make_attn_mask(jnp.asarray(active)[None], jnp.zeros(128, bool)))
        require(not attn[:, :, ~active].any(), "inactive keys reached valid tokens")
        p._set_context(d, {})
        np.testing.assert_array_equal(
            np.asarray(saved[code][0])[:, active], np.asarray(p.cache[0])[:, active]
        )
    print("HistoryPolicy, rank-2 demo mask, dense/sparse caches and six masked paths passed on CPU.")


if __name__ == "__main__":
    main()
