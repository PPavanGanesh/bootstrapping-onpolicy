import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

# Import original env
import os
import sys
# Use LOCAL demo_generation if available
sys.path.append(os.path.dirname(__file__))
from demo_generation.envs.genesis_stacking import GenesisStackingEnv

class GenesisStackingPPOEnv(GenesisStackingEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Expand Observation Space to include keys needed for PPO state construction
        # AsyncVectorEnv requires all keys to be in observation_space
        self.observation_space.spaces.update({
            "ee_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
            "ee_quat": spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32),
            "cube_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3, 3), dtype=np.float32),
            "cube_quat": spaces.Box(low=-1, high=1, shape=(3, 4), dtype=np.float32),
            "pad_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
            "pad_quat": spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32),
            "target_cube_id": spaces.Box(low=0, high=3, shape=(), dtype=np.int32),
            "success_count": spaces.Box(low=0, high=3, shape=(), dtype=np.int32),
        })
        
    def step(self, action):
        # --- AUTO-GRASP CURRICULUM DISABLED ---
        # Leave the action untouched to avoid fighting the policy
            
        # 1. Execute action in simulation
        obs, sparse_reward, done, truncated, info = super().step(action)
        
        # Return executed action for PPO update
        info["executed_action"] = action.copy()
        
        # 2. Compute Dense Reward (ManiSkill-inspired)
        dense_reward = 0.0

        # Get state info
        ee_pos = obs["ee_pos"]
        cube_pos = obs["cube_pos"]
        pad_pos = obs["pad_pos"]
        target_id = int(obs["target_cube_id"])
        target_pos = cube_pos[target_id]

        # Distances
        dist_to_cube = np.linalg.norm(target_pos - ee_pos)

        if self.current_stage == 0:
            goal_pos = pad_pos
        elif self.current_stage == 1:
            goal_pos = cube_pos[0]
        else:
            goal_pos = cube_pos[1]
        dist_cube_to_goal = np.linalg.norm(target_pos - goal_pos)

        # Finger gap as grasp signal
        q_fingers = self.franka.get_qpos(self.dofs_idx[-2:]).cpu().numpy()
        finger_gap = float(np.sum(q_fingers))
        grip_closed = 1.0 - np.clip(finger_gap / 0.08, 0.0, 1.0)

        # A. Reach target cube (stronger weight, bounded)
        reach_reward = 2.0 * (1.0 - np.tanh(5.0 * dist_to_cube))
        dense_reward += reach_reward

        # B. Grasp bonus when close (stronger) and slightly lifted
        lift_height = target_pos[2] - self.table_top_z
        if dist_to_cube < 0.06 and lift_height > 0.015:
            dense_reward += 1.2 * grip_closed

        # C. Place/transport reward (distance to goal)
        place_reward = 1.0 - np.tanh(5.0 * dist_cube_to_goal)
        dense_reward += 1.2 * place_reward

        # D. Lift bonus when closed and lifted
        if lift_height > 0.015 and grip_closed > 0.4:
            dense_reward += 0.8 + np.clip(lift_height / 0.05, 0.0, 1.0)

        # E. Stability near goal (low velocity + near goal)
        try:
            v_norm = np.linalg.norm(self.cubes[target_id].get_v())
        except Exception:
            v_norm = 0.0
        if dist_cube_to_goal < 0.05 and v_norm < 0.1:
            dense_reward += 0.3

        # F. Stage completion bonus
        if sparse_reward > 0:
            dense_reward += 8.0

        # G. Mild time penalty
        dense_reward -= 0.002

        # --- Diagnostics similar to ManiSkill (stacking status flags) ---
        # Cube on pad (stage 0 target)
        cube0_on_pad = False
        if self.current_stage >= 0:
            dist_xy_pad = np.linalg.norm(cube_pos[0][:2] - pad_pos[:2])
            height_ok = abs(cube_pos[0][2] - (pad_pos[2] + 0.025)) < 0.02
            cube0_on_pad = (dist_xy_pad < 0.06) and height_ok

        # Cube1 on Cube0
        cube1_on_cube0 = False
        dist_xy_10 = np.linalg.norm(cube_pos[1][:2] - cube_pos[0][:2])
        dist_z_10 = cube_pos[1][2] - cube_pos[0][2]
        if dist_xy_10 < 0.05 and 0.045 < dist_z_10 < 0.06:
            cube1_on_cube0 = True

        # Cube2 on Cube1
        cube2_on_cube1 = False
        dist_xy_21 = np.linalg.norm(cube_pos[2][:2] - cube_pos[1][:2])
        dist_z_21 = cube_pos[2][2] - cube_pos[1][2]
        if dist_xy_21 < 0.05 and 0.045 < dist_z_21 < 0.06:
            cube2_on_cube1 = True

        # Grasp heuristic on target cube
        is_grasped_target = (dist_to_cube < 0.06) and (finger_gap < 0.04)

        info.update({
            "cube0_on_pad": cube0_on_pad,
            "cube1_on_cube0": cube1_on_cube0,
            "cube2_on_cube1": cube2_on_cube1,
            "stack_complete": cube0_on_pad and cube1_on_cube0 and cube2_on_cube1,
            "is_grasped_target": is_grasped_target,
        })

        return obs, dense_reward, done, truncated, info
