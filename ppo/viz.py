import argparse
import torch
import numpy as np
import os
import cv2
# Force EGL
os.environ["PYOPENGL_PLATFORM"] = "egl"

import sys
import time
import imageio
from torch.distributions import Normal
import torch.nn.functional as F

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env import GenesisStackingPPOEnv
from train import Agent, RunningMeanStd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1000, help="Maximum steps per episode")
    parser.add_argument("--output", type=str, default="curriculum_viz.mp4", help="Output video path")
    parser.add_argument("--width", type=int, default=1280, help="Resolution Width")
    parser.add_argument("--height", type=int, default=720, help="Resolution Height")
    parser.add_argument("--stage", type=int, default=3, help="Stage to visualize (1, 2, or 3)")
    args = parser.parse_args()

    device = torch.device(args.device)
    
    print(f"Initializing HD Environment ({args.width}x{args.height}) for Stage {args.stage}...")
    # HD Environment
    env = GenesisStackingPPOEnv(
        show_viewer=False,
        # render_mode="rgb_array", # Not used in constructor, handled by camera_res
        max_episode_steps=args.max_steps,
        camera_res=(args.width, args.height),
        skill_stage=args.stage,
        n_envs=1 # Visualization is single env
    )
    
    frames = []
    
    # Model 
    print("Loading model...")
    action_dim = env.action_space.shape[0]
    agent = Agent(device, action_dim).to(device)
    state_dim = 43 # Curriculum Env has 43
    state_rms = RunningMeanStd(shape=(state_dim,))
    
    # Load Checkpoint
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint {args.ckpt} not found")
        return

    print(f"Loading checkpoint from {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    agent.actor.load_state_dict(checkpoint["actor"])
    
    if "rms_mean" in checkpoint:
        state_rms.mean = checkpoint["rms_mean"]
        state_rms.var = checkpoint["rms_var"]
        print("Loaded running mean/std stats")
    else:
        print("Warning: RMS stats not found in checkpoint, using default")

    agent.eval()

    for ep in range(args.episodes):
        print(f"Episode {ep+1}/{args.episodes}")
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0
        step = 0
        
        while not (done or truncated) and step < args.max_steps:
            # Obs Image is High Res: (N, C, H, W) or (C, H, W) depending on env n_envs=1 logic
            # Env n_envs=1 usually returns batched (1, C, H, W) in my implementation?
            # Let's check env.py _get_obs.
            # "if self.n_envs > 1: ... else: rgb = np.transpose(rgb, (2, 0, 1))"
            # It seems it expects scalar behavior if n_envs=1? 
            # BUT GenesisStackingPPOEnv inherits n_envs.
            # Let's assume obs["image"] is (1, 3, H, W) if n_envs=1 was passed to parent or handled.
            # Wait, base_env handles n_envs logic.
            
            hd_image = obs["image"] # (1, 3, H, W) likely
            if len(hd_image.shape) == 3:
                hd_image = hd_image[None] # (1, 3, H, W)
                
            # Frame for video (H, W, 3)
            # Take first env
            frame_hd = np.transpose(hd_image[0], (1, 2, 0)).astype(np.uint8)
            frames.append(frame_hd)
            
            # Downscale for Agent
            hd_tensor = torch.from_numpy(hd_image.copy()).float().to(device) # (1, 3, H, W)
            low_res_tensor = F.interpolate(hd_tensor, size=(128, 128), mode='bilinear', align_corners=False)
            img_input = low_res_tensor / 255.0
            
            # Construct State Vector
            target_ids = obs["target_cube_id"].astype(int)
            target_id = target_ids[0]
            
            target_pos = obs["cube_pos"][target_id] # (1, 3) ? env.py logic
            # If n_envs=1, obs["cube_pos"] might be (3, 1, 3)? 
            # In env.py: `cube_pos = np.stack([...], axis=0)` -> (3, N, 3).
            # So obs["cube_pos"] is (3, 1, 3).
            # obs["cube_pos"][0] is (1, 3). YES.
            
            # But wait, logic in train.py was using obs["cube_pos"][target_id].
            # If target_id is 0, then we access (1, 3).
            
            target_pos = obs["cube_pos"][target_id] # (1, 3)
            target_quat = obs["cube_quat"][target_id]
            
            ee_pos = obs["ee_pos"] 
            pad_pos = obs["pad_pos"]
            
            vec_ee_to_cube = target_pos - ee_pos
            vec_cube_to_pad = pad_pos - target_pos
            
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
            
            success_arr = obs["success_count"].reshape(-1, 1).astype(np.float32)
            target_oh = np.zeros((1, 3), dtype=np.float32)
            target_oh[0, target_id] = 1.0
            
            stage_id_arr = obs["stage_id"].reshape(-1, 1).astype(np.float32)
            
            state_vec = np.concatenate([
                obs["joints"],
                obs["ee_pos"], obs["ee_quat"],
                target_pos, target_quat,
                obs["pad_pos"], obs["pad_quat"],
                vec_ee_to_cube, vec_cube_to_pad,
                dist_ee_to_cube, dist_cube_to_pad,
                success_arr, target_oh,
                stage_id_arr
            ], axis=1) # (1, 43)
            
            # Normalize
            state_norm = (state_vec - state_rms.mean) / np.sqrt(state_rms.var + 1e-8)
            state_tensor = torch.from_numpy(state_norm).float().to(device)
            
            # Get Action
            with torch.no_grad():
                mean = agent.actor(img_input, state_tensor)
                action = mean
                
            next_obs, reward, done, truncated, info = env.step(action.cpu().numpy()[0])
            
            total_reward += reward
            obs = next_obs
            step += 1
            
            if step % 50 == 0:
                 print(f"Step {step}: Reward={reward.item():.3f}")
            
        print(f"Episode finished. Steps: {step}, Total Reward: {total_reward.item():.2f}")

    if len(frames) > 0:
        print(f"Saving HD video to {args.output} (frames: {len(frames)})...")
        try:
            imageio.mimsave(args.output, frames, fps=30)
            print(f"Video saved successfully to {os.path.abspath(args.output)}")
        except Exception as e:
            print(f"Failed to save video: {e}")

if __name__ == "__main__":
    main()
