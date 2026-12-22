import gymnasium as gym
for task in ['PolicyIK-UR5-Wuji-v0','PolicyIK-UR5-Wuji-Eval-v0']:
    gym.register(task,entry_point='policyik_sim.tasks.env_cfg:MixedEnv',disable_env_checker=True)
