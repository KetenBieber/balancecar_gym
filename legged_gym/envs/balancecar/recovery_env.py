# 自站立行为env,初衷是让平衡车在倒下姿态完成自站立然后再切换正常运动的model，这里是训练自站立的model

import numpy as np
import torch

from isaacgym import gymtorch
from isaacgym.torch_utils import torch_rand_float
from legged_gym.envs.base.legged_robot import LeggedRobot