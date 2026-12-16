"""Shared A/B diagnostic contexts. Pass real multi_attempt module and a fresh 0-degree Task."""
import hashlib
import numpy as np
from controls import tensor_hash, context_hash
from plan import require, seeds


def source(m, t, task_name, i, angles):
    """Return 25-step neutral history, fixed-command replays, and the A/B audit keys.

    Create a fresh task environment per scene. No writes or policy parameter updates.
    A diagnostic trajectory truncated at 25 is never a task-failure label.
    """
    require(t.l2 is not None and not t.l2.compensating and t.l2.theta_abs == 0,
            "diagnostics require uncompensated theta=0")
    require(t.stop_fn is None and t.args.replan_steps == 5, "runner mismatch")
    cm, env = t.common, t.env
    require(cm.NUM_STEPS_WAIT == 10, "settling mismatch")
    ik = seeds(task_name,i)
    prior, rng = np.random.get_state(), m.policy_rng_get(t.policy)
    n = m.n_property_initializers(env)
    def rewind():
        np.random.seed(ik["reset"])
        m.truncate_property_initializers(env,n)
    try:
        rewind()
        t.stop_fn = lambda rec: rec["step"] == 24
        first = m.run_attempt(t,i,1,ik["collect"],[],None,None,[])
        neutral = t.last_arrays
        require(not first["success"] and first["ended_by"]=="stop_hook", "early success; log and audit")
        context_hash(neutral)
        h = hashlib.sha256((str(ik["query"])+"\n"+t.prompt).encode())
        for k in ("top","wrist","state"):
            h.update(tensor_hash(neutral[k][0]).encode())
        audit = dict(u0=tensor_hash(neutral["actions"]), query=h.hexdigest(),
                     scene=first["scene"])
        histories = {}
        for theta in (0,*angles):
            rewind()
            env.reset()
            obs = env.set_init_state(t.init_states[i])
            require(m.scene_digest(env)==first["scene"], "replay scene mismatch")
            t.l2.begin(i)
            for _ in range(cm.NUM_STEPS_WAIT):
                obs,_,done,_ = env.step(cm.DUMMY_ACTION)
                require(not done, "terminated while settling")
            t.l2.theta = float(theta)
            frames = dict(top=[],wrist=[],state=[])
            for u in neutral["actions"]:
                a,b = cm.obs_to_images(obs)
                frames["top"].append(a.copy())
                frames["wrist"].append(b.copy())
                frames["state"].append(cm.obs_to_state(obs).copy())
                obs,_,done,_ = env.step(u.tolist())
                require(not done, "unexpected early termination during controlled replay")
            response = {k: np.stack(v) for k,v in frames.items()}
            response["actions"] = neutral["actions"].copy()
            for k in frames:
                require(np.array_equal(response[k][0],neutral[k][0]), "first input changed: "+k)
            if theta == 0:
                require(context_hash(response)==context_hash(neutral),"neutral replay drift")
            else:
                histories[theta] = response
            if abs(theta)==37:
                audit["r_minus" if theta<0 else "r_plus"] = context_hash(response)
        return {k:neutral[k] for k in ("top","wrist","state","actions")}, histories, audit
    finally:
        t.stop_fn=None
        t.l2.begin(i)
        m.truncate_property_initializers(env,n)
        np.random.set_state(prior)
        m.policy_rng_set(t.policy,rng)
