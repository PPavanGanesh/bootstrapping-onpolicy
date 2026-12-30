import argparse
import os
import sys
import time
import numpy as np
import torch

# Add repo root to path to import envs
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Use the demo_generation environment (matches how demos were collected)
from demo_generation.envs.genesis_stacking import GenesisStackingEnv
from stacking_bc_model import StackingBCPolicy

def parse_args():
    parser = argparse.ArgumentParser("Evaluate BC policy on Genesis stacking")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="checkpoints/bc/bc_stacking.pt",
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--viewer", action="store_true", help="Show viewer")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Env (demo_generation version; no fixed_order arg)
    env = GenesisStackingEnv(show_viewer=args.viewer)
    # global episode success counter
    episode_successes = 0

    # Load Model
    model = StackingBCPolicy(
        img_channels=3,
        state_dim=42,
        action_dim=9
    ).to(device)
    
    if not os.path.exists(args.ckpt):
        print(f"Checkpoint not found: {args.ckpt}")
        return

    print(f"Loading checkpoint: {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    stats = checkpoint.get("stats", None)
    if stats is None:
        print("Warning: No stats found in checkpoint. Using raw values.")
    else:
        print("Loaded normalization stats.")
        # Move stats to device
        for k in stats:
            stats[k] = stats[k].to(device)

    success_count = 0
    
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        
        print(f"Episode {ep+1}/{args.episodes} started...")
        
        while not done and step < args.max_steps:
            # Prepare input
            img = obs["image"]  # (3, H, W), uint8
            img_tensor = torch.from_numpy(img.copy()).float().unsqueeze(0).to(device) / 255.0

            # Build state: joints + ee pose + target cube pose + pad pose + relative vectors/distances + phase info
            joints = obs["joints"]
            ee_pos = obs["ee_pos"]
            ee_quat = obs["ee_quat"]
            cube_pos = obs["cube_pos"]
            cube_quat = obs["cube_quat"]
            pad_pos = obs["pad_pos"]
            pad_quat = obs["pad_quat"]
            target_id = int(obs["target_cube_id"])
            target_pos = cube_pos[target_id]
            target_quat = cube_quat[target_id]
            vec_ee_to_cube = target_pos - ee_pos
            vec_cube_to_pad = pad_pos - target_pos
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube).reshape(1)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad).reshape(1)
            progress = float(obs.get("success_count", 0))
            success_arr = np.array([progress], dtype=np.float32)
            target_oh = np.eye(3, dtype=np.float32)[target_id]

            state = np.concatenate(
                [
                    joints,
                    ee_pos,
                    ee_quat,
                    target_pos,
                    target_quat,
                    pad_pos,
                    pad_quat,
                    vec_ee_to_cube,
                    vec_cube_to_pad,
                    dist_ee_to_cube,
                    dist_cube_to_pad,
                    success_arr,
                    target_oh,
                ],
                axis=-1,
            )
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)

            if stats is not None:
                state_tensor = (state_tensor - stats["state_mean"]) / stats["state_std"]
            
            with torch.inference_mode():
                action_tensor = model(img_tensor, state_tensor)
                
                if stats is not None:
                    action_tensor = action_tensor * stats["action_std"] + stats["action_mean"]

                action = action_tensor.cpu().numpy()[0]
            
            # --- Action Processing ---
            
            # --- RAW ACTION EXECUTION ---
            # No Smoothing
            # No Heuristics
            
            # The model outputs normalized action, which we denormalized above.
            # We just execute it directly.
            
            # action is already denormalized in the inference block above:
            # action = action_tensor.cpu().numpy()[0]
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs = next_obs

            # Success when env signals termination OR we've stacked all three cubes (success_count==2)
            progress = float(obs.get("success_count", 0))
            if terminated or progress >= 2:
                print(f"Episode {ep+1}: SUCCESS")
                episode_successes += 1
                done = True
            
            step += 1
            if args.viewer:
                # Slow down for visualization if needed
                # time.sleep(0.01)
                pass
        
        if not done:
            print(f"Episode {ep+1}: TIMEOUT")

    print(f"Evaluation finished. Success Rate: {episode_successes}/{args.episodes} ({episode_successes/args.episodes*100:.1f}%)")

if __name__ == "__main__":
    main()
