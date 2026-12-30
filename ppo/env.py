
import torch
import numpy as np
import genesis as gs
from gymnasium import spaces
from base_env import GenesisStackingEnv

class GenesisStackingPPOEnv(GenesisStackingEnv):
    def __init__(
        self,
        max_episode_steps=1000,
        camera_res=(128, 128),
        skill_stage=1,
        workspace_x=None,
        workspace_y=None,
        workspace_z_min=None,
        workspace_z_max=None,
        hover_height=None,
        **kwargs
    ):
        # Define Workspace Limits (Red Box)
        # You can reduce the box size by changing these values:
        self.ws_x = tuple(workspace_x) if workspace_x is not None else (0.25, 0.65)
        self.ws_y = tuple(workspace_y) if workspace_y is not None else (-0.20, 0.20)
        # Set Z/hover before base init so debug viz uses the requested bounds immediately
        self.ws_z_min = float(workspace_z_min) if workspace_z_min is not None else 0.20
        self.ws_z_max = float(workspace_z_max) if workspace_z_max is not None else 1.00
        self.hover_height = float(hover_height) if hover_height is not None else 0.30
        
        super().__init__(camera_res=camera_res, **kwargs)
        
        if self.backend == gs.cuda:
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            
        self.episode_step_count = 0
        self.max_episode_steps = max_episode_steps
        self.skill_stage = skill_stage  # default start stage
        print(f"[DEBUG] Initialized Staged Env (Stage {self.skill_stage}) with max_episode_steps={self.max_episode_steps}")
        
        # Previous state for reward calculation
        self.prev_obs = None
        self.prev_info = None
        
        # Define Action Space (4D: dx, dy, dz, gripper)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def update_curriculum(self, global_step):
        """
        Updates the curriculum stage based on global_step.
        Stage 1: Reach Only
        Stage 2: Reach + Grasp
        Stage 3: Pick + Lift
        """
        # Simple schedule logic (can be tuned)
        # E.g.
        # 0 - 100k steps: Stage 1 mostly
        # 100k - 300k steps: Stage 2 mixed
        # 300k+ steps: Stage 3
        
        # Probability based sampling
        p1, p2, p3 = 0.0, 0.0, 0.0
        
        if global_step < 100000:
            p1, p2, p3 = 1.0, 0.0, 0.0
        elif global_step < 200000:
             # Transition 1->2
             alpha = (global_step - 100000) / 100000.0
             p1 = 1.0 - alpha
             p2 = alpha
        elif global_step < 400000:
             # Stage 2 dominant
             p1, p2, p3 = 0.1, 0.8, 0.1
        elif global_step < 500000:
             # Transition 2->3
             alpha = (global_step - 400000) / 100000.0
             p1 = 0.0
             p2 = 1.0 - alpha
             p3 = alpha
        else:
             # Stage 3 dominant
             p1, p2, p3 = 0.05, 0.15, 0.8
             
        # Normalize just in case
        total = p1 + p2 + p3
        p1, p2, p3 = p1/total, p2/total, p3/total
        
        # Sample NEW stage for the NEXT episode
        # Note: We usually update this between episodes, but here we just update the internal state
        # effectively for the next reset.
        # However, if n_envs > 1, all envs share this property? 
        # Yes, standard PPO usually syncs curriculum.
        self.skill_stage = np.random.choice([1, 2, 3], p=[p1, p2, p3])

    def _get_obs(self):
        obs = super()._get_obs()
        # Expose stage_id in observation
        # Normalize: 1->0.0, 2->0.5, 3->1.0 or just 1,2,3
        # Requested "Stage-wise curriculum (3 stages)... expose it (normalized if needed)"
        # Let's add it as a key.
        stage_norm = (self.skill_stage - 1) / 2.0 
        obs["stage_id"] = np.full(self.n_envs, stage_norm, dtype=np.float32)
        return obs
        
    def reset(self, seed=None, options=None):
        # We might want to randomize based on stage here
        # e.g. Stage 1: Cube anywhere
        # Stage 2: Cube reachable
        # But base_env spawn logic is already general.
        obs, info = super().reset(seed=seed, options=options)
        
        self.episode_step_count = 0
        
        # Augment obs with stage
        obs["stage_id"] = np.full(self.n_envs, (self.skill_stage - 1) / 2.0, dtype=np.float32)
        
        # Initialize Prev Obs/Info
        self.prev_obs = obs
        
        # Calculate initial info for prev_info
        # We need "cube_in_gripper", "success", "table_height"
        
        # Basic check for gripper holding
        # This duplicates logic in step/compute_reward slightly but needed for t=0
        gripper_width = np.sum(obs["joints"][:, -2:], axis=1) # (N,)
        cube_in_gripper = np.logical_and(gripper_width > 0.035, gripper_width < 0.065).astype(np.float32)
        
        # Success (Stage 3 logic)
        target_id = 0
        cube_pos = obs["cube_pos"][target_id] # (N, 3)
        cube_z = cube_pos[:, 2]
        success = (cube_z > (self.table_top_z + 0.10)).astype(np.float32)
        
        # Batched Prev Info
        # Since compute_reward iterates or handles batch, we need to pass data structure matching.
        # The provided compute_reward takes SINGLE obs/info or BATCH?
        # The provided code:
        # ee_pos = np.asarray(obs["ee_pos"], dtype=np.float32)
        # dist = np.linalg.norm(ee_pos - cube_pos) <-- This looks SCALAR (numpy implicit broadcasting if shapes match?)
        # BUT Gym vector envs return Batched Obs.
        # I need to vectorize the provided reward function or run it in a loop.
        # The provided code uses simple `np.linalg.norm` without `axis`. This implies it's written for a SINGLE env.
        # I MUST VECTORIZE it or loop it.
        # Given "clean PPO-friendly reward function" and "drop-in detailed code", I will adapt it to handle batches.
        
        self.prev_info = {
            "cube_in_gripper": cube_in_gripper,
            "success": success,
            "table_height": np.full(self.n_envs, self.table_top_z, dtype=np.float32)
        }
        
        return obs, info

    def step(self, action):
        self.episode_step_count += 1
        
        # Action: (N, 4)
        if len(action.shape) == 1:
            action = action[None, :] 
            
        # 1. Execute Low-Level Action
        ee_pos_current = self.franka.get_link("hand").get_pos().cpu().numpy() # (N, 3)
        
        # Action Scaling
        pos_action = action[:, :3] * 0.05 
        target_pos_raw = ee_pos_current + pos_action 
        
        # Clip to Workspace
        target_pos = self._clip_to_workspace(target_pos_raw)
        
        # Safety Penalty logic (kept from previous but maybe not used in new reward?)
        # New reward is "uses only distance-based shaping", "reach+grasp", "full pick".
        # It doesn't mention safety penalty. I will REMOVE it or keep it separate in info but NOT add to reward
        # so I strictly follow "modify ONLY ... to add 1) ... 2) clean reward function".
        # The new reward function seems comprehensive. I will exclude old safety penalty from 'reward' variable.
        
        # Orientation: Fixed Downwards
        target_quat = torch.tensor([0, 1, 0, 0], device=self.device).repeat(self.n_envs, 1)
        
        # Gripper
        gripper_cmd = action[:, 3]
        target_width = np.where(gripper_cmd > 0, 0.0, 0.08)
        
        # IK
        q_target = self.franka.inverse_kinematics(
            link=self.franka.get_link("hand"),
            pos=torch.tensor(target_pos, device=self.device),
            quat=target_quat
        )
        
        finger_pos = target_width / 2.0
        dofs_ctrl = q_target.cpu().numpy()
        dofs_ctrl[:, -2] = finger_pos
        dofs_ctrl[:, -1] = finger_pos
        
        self.franka.control_dofs_position(dofs_ctrl, self.dofs_idx)
        self.scene.step()
        
        # 2. Get Observation
        obs = self._get_obs()
        
        # 3. Construct Info for Reward
        target_id = 0 # Default target
        gripper_width = np.sum(obs["joints"][:, -2:], axis=1) # (N,)
        # Open is ~0.08, Closed on nothing is 0.0. Cube is 0.05.
        # Cube in gripper if width is around 0.05 AND gripper commanded closed?
        # Or just width check.
        # Code says: cube_in_gripper change 0->1.
        # Let's say: 0.035 < width < 0.065
        is_holding = np.logical_and(gripper_width > 0.035, gripper_width < 0.065).astype(np.float32)
        
        cube_pos = obs["cube_pos"][target_id]
        cube_z = cube_pos[:, 2]
        
        # Success: Holding AND Lifted
        is_success = np.logical_and(
            is_holding > 0.5,
            cube_z > (self.table_top_z + 0.10)
        ).astype(np.float32)
        
        # Table Height
        table_heights = np.full(self.n_envs, self.table_top_z, dtype=np.float32)
        
        current_info = {
            "cube_in_gripper": is_holding,
            "success": is_success,
            "table_height": table_heights
        }
        
        # 4. Check Termination
        # Stage 1: Reach Only (End if close or timeout)
        # Stage 2: Reach + Grasp (End if grasped or timeout)
        # Stage 3: Full Pick (End if success or timeout)
        
        terminated = np.zeros(self.n_envs, dtype=bool)
        truncated = np.zeros(self.n_envs, dtype=bool)
        
        # Timeout
        if self.episode_step_count >= self.max_episode_steps:
            truncated[:] = True

        ee_pos = obs["ee_pos"]
        dist = np.linalg.norm(ee_pos - cube_pos, axis=1)

        if self.skill_stage == 1:
            # End if close? "episode ends when the end-effector is within a small distance"
            success_stage_1 = dist < 0.02
            # terminated[success_stage_1] = True # Optional: Terminate on reach?
            # User says: "Stage 1 = reach only: episode ends when ... within small distance ... or timeout"
            terminated[success_stage_1] = True
            
        elif self.skill_stage == 2:
            # "episode ends when the cube is grasped or on timeout"
            # Grasp = is_holding
            success_stage_2 = is_holding > 0.5
            terminated[success_stage_2] = True
            
        elif self.skill_stage == 3:
            # "success is true when ... height exceeds ... . episode ends when success/timeout??"
            # Usually we let it hold for a bit or just end.
            # "Stage 3 = full pick + lift... success is true when..."
            # Implies we probably end on success.
            terminated[is_success > 0.5] = True

        # Global Done
        dones = np.logical_or(terminated, truncated)
        
        # 5. Compute Reward
        # We need to Vectorize the provided compute_reward logic. 
        # I'll perform a loop over envs for safety/clarity matching the provided scaler code,
        # OR implement a vectorized version. 
        # Vectorized is MUCH faster for PPO. Using provided code as template.
        
        rewards = []
        infos = []
        
        # PREPARE single-step inputs for the loop/vectorization
        # Current Obs/Info are batched. Prev are batched.
        
        # Let's write a wrapper that handles the vectorization by calling the user's function in a loop
        # or adapting it heavily.
        # Since user provided a specific function signature, I'll assume they want THAT logic.
        # I will adapt the function to work on Batched Numpy arrays directly!
        # The provided function uses `np.linalg.norm` which reduces to scalar if not careful.
        # I'll inject the function into the class as a staticmethod but vectorized.
        
        r_total, r_info = self.compute_reward_vectorized(
            obs, self.prev_obs, current_info, self.prev_info, dones, self.skill_stage
        )
        
        # Update Prev
        self.prev_obs = obs
        self.prev_info = current_info
        
        return obs, r_total, terminated, truncated, r_info

    def compute_reward_vectorized(self, obs, prev_obs, info, prev_info, done, stage_id):
        # Allow vectorized inputs
        # Extract Batch Size
        N = self.n_envs
        
        # Positions
        ee_pos        = obs["ee_pos"]         # (N, 3)
        # obs["cube_pos"] is (3, N, 3). We need target cube (0) -> (N, 3)
        cube_pos      = obs["cube_pos"][0]
        prev_ee_pos   = prev_obs["ee_pos"]
        prev_cube_pos = prev_obs["cube_pos"][0]

        # Distances (Axis=1)
        dist      = np.linalg.norm(ee_pos - cube_pos, axis=1)
        prev_dist = np.linalg.norm(prev_ee_pos - prev_cube_pos, axis=1)

        # Heights
        cube_h      = cube_pos[:, 2]
        prev_cube_h = prev_cube_pos[:, 2]
        table_h     = info["table_height"] # (N,)

        # Flags
        cube_in_gripper      = info["cube_in_gripper"]       # (N,)
        prev_cube_in_gripper = prev_info["cube_in_gripper"]
        success      = info["success"]
        prev_success = prev_info.get("success", np.zeros_like(success))

        # ---------- Hyperparameters ----------
        alpha_dist   = 5.0      
        w_reach      = 1.0      
        w_lift       = 2.0      

        lift_target  = table_h + 0.10   # Broadcasting (N,)
        reach_clip   = 0.4              

        R_GRASP      = 1.0
        R_SUCCESS    = 5.0
        R_DROP       = 2.0
        R_FAIL       = 1.0
        step_penalty = 0.001

        # ---------- Distance shaping ----------
        dist_clamped      = np.clip(dist,      0.0, reach_clip)
        prev_dist_clamped = np.clip(prev_dist, 0.0, reach_clip)

        phi_dist      = np.exp(-alpha_dist * dist_clamped)
        prev_phi_dist = np.exp(-alpha_dist * prev_dist_clamped)

        r_reach = w_reach * (phi_dist - prev_phi_dist)

        # ---------- Lift shaping ----------
        def norm_height(h):
            den = lift_target - table_h
            den = np.where(den < 1e-3, 1e-3, den) # Safety
            return np.clip((h - table_h) / den, 0.0, 1.0)

        phi_lift      = norm_height(cube_h)
        prev_phi_lift = norm_height(prev_cube_h)

        # Vectorized Conditional
        r_lift = np.zeros(N, dtype=np.float32)
        if stage_id == 3:
            mask = cube_in_gripper > 0.5
            r_lift[mask] = w_lift * (phi_lift[mask] - prev_phi_lift[mask])

        # ---------- Grasp bonus ----------
        r_grasp = np.zeros(N, dtype=np.float32)
        if stage_id in (2, 3):
            # 0->1 transition
            mask_grasp = (cube_in_gripper > 0.5) & (prev_cube_in_gripper <= 0.5)
            r_grasp[mask_grasp] = R_GRASP

        # ---------- Success bonus ----------
        r_success = np.zeros(N, dtype=np.float32)
        if stage_id == 3:
            # done and success
            mask_success = done & (success > 0.5)
            r_success[mask_success] = R_SUCCESS

        # ---------- Drop penalty ----------
        r_drop = np.zeros(N, dtype=np.float32)
        if stage_id in (2, 3):
            # 1->0 transition and NOT success (accidental drop)
            mask_drop = (prev_cube_in_gripper > 0.5) & (cube_in_gripper <= 0.5) & (success < 0.5)
            r_drop[mask_drop] = -R_DROP

        # ---------- Fail penalty ----------
        r_fail = np.zeros(N, dtype=np.float32)
        # Done and NOT success
        mask_fail = done & (success < 0.5)
        r_fail[mask_fail] = -R_FAIL

        # ---------- Time penalty ----------
        r_time = np.full(N, -step_penalty, dtype=np.float32)

        # ---------- Stage-specific masking ----------
        reward = np.zeros(N, dtype=np.float32)
        
        if stage_id == 1:
            reward = r_reach + r_time
        elif stage_id == 2:
            reward = r_reach + r_grasp + r_time
        else:
            reward = (
                r_reach
                + r_lift
                + r_grasp
                + r_success
                + r_drop
                + r_fail
                + r_time
            )

        info_reward = {
            "r_total":    reward,
            "r_reach":    r_reach,
            "r_lift":     r_lift,
            "r_grasp":    r_grasp,
            "r_success":  r_success,
            "r_drop":     r_drop,
            "r_fail":     r_fail,
            "r_time":     r_time,
            "stage_id":   np.full(N, stage_id, dtype=np.int32),
        }

        return reward, info_reward

    def _clip_to_workspace(self, pos):
        # pos is (N, 3)
        pos[:, 0] = np.clip(pos[:, 0], self.ws_x[0], self.ws_x[1])
        pos[:, 1] = np.clip(pos[:, 1], self.ws_y[0], self.ws_y[1])
        pos[:, 2] = np.clip(pos[:, 2], self.ws_z_min, self.ws_z_max)
        return pos

