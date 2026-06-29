from yourdfpy import URDF
import numpy as np
from isaacgym import gymutil
from isaacgym import gymapi
import math
from isaacgym import gymtorch
import torch
import os
import sys


# 简单验证urdf的关系

robot = URDF.load('../resources/robot/balancecar/urdf/balancecar_ref.urdf')
# robot.show()


# 在isaacgym中查看刚体与自由度设置是否正确

def print_asset_info(asset, name):
  """ 打印asset信息 """
  print("======== Asset info %s: ========" % (name))
  num_bodies = gym.get_asset_rigid_body_count(asset)
  num_joints = gym.get_asset_joint_count(asset)
  num_dofs = gym.get_asset_dof_count(asset)
  print("Got %d bodies, %d joints, and %d DOFs" %
        (num_bodies, num_joints, num_dofs))

  # Iterate through bodies
  print("Bodies:")
  for i in range(num_bodies):
    name = gym.get_asset_rigid_body_name(asset, i)
    print(" %2d: '%s'" % (i, name))

  # Iterate through joints
  print("Joints:")
  for i in range(num_joints):
    name = gym.get_asset_joint_name(asset, i)
    type = gym.get_asset_joint_type(asset, i)
    type_name = gym.get_joint_type_string(type)
    print(" %2d: '%s' (%s)" % (i, name, type_name))

  # iterate through degrees of freedom (DOFs)
  print("DOFs:")
  for i in range(num_dofs):
    name = gym.get_asset_dof_name(asset, i)
    type = gym.get_asset_dof_type(asset, i)
    type_name = gym.get_dof_type_string(type)
    print(" %2d: '%s' (%s)" % (i, name, type_name))


def print_actor_info(gym, env, actor_handle):
  """ 打印actor信息 """
  name = gym.get_actor_name(env, actor_handle)

  body_names = gym.get_actor_rigid_body_names(env, actor_handle)
  body_dict = gym.get_actor_rigid_body_dict(env, actor_handle)

  joint_names = gym.get_actor_joint_names(env, actor_handle)
  joint_dict = gym.get_actor_joint_dict(env, actor_handle)

  dof_names = gym.get_actor_dof_names(env, actor_handle)
  dof_dict = gym.get_actor_dof_dict(env, actor_handle)

  print(body_names)
  print(body_dict)
  print()

  print(joint_names)
  print(joint_dict)
  print()

  print(dof_names)
  print(dof_dict)
  print()

  # Get body state information
  body_states = gym.get_actor_rigid_body_states(env, actor_handle, gymapi.STATE_ALL)

  print(body_states['pose'])
  print(body_states['vel'])
  print()

  body_positions = body_states['pose']['p']
  for i in range(len(body_names)):
    print("Body '%s' has position" % body_names[i], body_positions[i])
  
  # 拿到自由度
  dof_states = gym.get_actor_dof_states(env, actor_handle, gymapi.STATE_ALL)

  print(dof_states)
  print()

  dof_positions = dof_states['pos']
  for i in range(len(dof_names)):
    print("DOF '%s' has position" % dof_names[i], dof_positions[i])


# 初始化gym
gym = gymapi.acquire_gym()

# create a simulator
sim_params = gymapi.SimParams()
sim_params.use_gpu_pipeline = False
sim_params.substeps = 2
sim_params.dt = 1.0 / 60.0

sim_params.physx.solver_type = 1
sim_params.physx.num_position_iterations = 4
sim_params.physx.num_velocity_iterations = 1
sim_params.physx.num_threads = 4
sim_params.physx.use_gpu = True
# sim_params.physx.max_gpu_contact_pairs = 256 * 1024

sim = gym.create_sim(0, 0,
                     gymapi.SIM_PHYSX, sim_params)

if sim is None:
  print("*** Failed to create sim")
  quit()

# get Current Workspace Directory
print("Working directory: %s" % os.getcwd())  

# viewer
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
  raise ValueError('*** Failed to create viewer')

plane_params = gymapi.PlaneParams()
gym.add_ground(sim, gymapi.PlaneParams())


# set up the env grid 设置环境边界（每个actor的活动边界（这里是半边长））
num_envs = 4
spacing = 1.5
env_lower = gymapi.Vec3(-spacing, 0.0, -spacing)
env_upper = gymapi.Vec3(spacing, spacing, spacing)

# 加载asset
asset_root = "../resources/robot/balancecar"
asset_files = "urdf/balancecar_ref.urdf"
asset_names = "balancecar"


asset_options = gymapi.AssetOptions()
# 是否固定底座到世界,机械臂设为True,移动机器人设置为False
asset_options.fix_base_link = False
# 所有DOF的默认驱动模式
asset_options.default_dof_drive_mode = gymapi.DOF_MODE_EFFORT
asset_options.angular_damping = 0.0

# load_asset会将asset_root 和 asset_files拼接
# 如果有mesh/stl文件，URDF解析器会去asset_root/meshes/xxx.stl , asset_root/materials/xxx.png
asset = gym.load_asset(sim, asset_root, "urdf/balancecar_ref.urdf",asset_options)

if asset is None:
  print("*** Failed to load asset '%s'" % (asset, asset_root))
  quit()

# 打印asset信息
print_asset_info(asset, asset_names)


# actor的初始位置
initial_pose = gymapi.Transform()
initial_pose.p = gymapi.Vec3(0.0, 2.0, 0.0325)
initial_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)


# 创建一个env
env = gym.create_env(sim, env_lower, env_upper, 1)
# 创建一个actor
balancecar = gym.create_actor(env, asset, initial_pose, 'balancecar', -1, 0)


# Look at the env
cam_pos = gymapi.Vec3(8, 4, 1.5)
cam_target = gymapi.Vec3(0, 2, 1.5)
gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

while not gym.query_viewer_has_closed(viewer):

  # step the physics
  gym.simulate(sim)
  gym.fetch_results(sim, True)

  # update the viewer
  gym.step_graphics(sim)
  gym.draw_viewer(viewer, sim, True)

  gym.sync_frame_time(sim)



print("Done")
gym.destroy_viewer(viewer)
gym.destroy_sim(sim)
