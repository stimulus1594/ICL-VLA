import sys
from libero_icl import common
suite = common.get_suite("libero_spatial"); task = suite.get_task(0)
env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
env.reset(); obs = env.set_init_state(suite.get_task_init_states(0)[0])
for _ in range(10): obs,_,_,_ = env.step(common.DUMMY_ACTION)
i,w = common.obs_to_images(obs)
print("RESULT", i.std(), w.std())
