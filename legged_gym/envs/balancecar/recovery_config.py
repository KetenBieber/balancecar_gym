# 自站立行为config

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class RecoveryCfg(LeggedRobotCfg):
  class env(LeggedRobotCfg.env):
    pass

  class terrain(LeggedRobotCfg.terrain):
    pass

  
  pass