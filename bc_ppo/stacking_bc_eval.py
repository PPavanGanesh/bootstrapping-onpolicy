import argparse
import os
import sys
import time
import numpy as np
import torch
import imageio

# Add repo root to path to import envs
# Use LOCAL demo_generation if available
sys.path.append(os.path.dirname(__file__))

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
    parser.add_argument("--viewer_res", type=int, nargs=2, default=[960, 640], help="Viewer resolution (width height)")
    parser.add_argument("--camera_res", type=int, nargs=2, default=[256, 256], help="Camera render resolution for policy/video (width height)")
    parser.add_argument("--sim_dt", type=float, default=0.002, help="Physics timestep (seconds)")
    parser.add_argument("--sim_substeps", type=int, default=30, help="Physics substeps per action; lower = faster")
    parser.add_argument("--record_path", type=str, default="bc_eval_videos", help="Optional path to save rollout video (mp4/gif)")
    parser.add_argument("--record_fps", type=int, default=20, help="FPS for saved video")
    return parser.parse_args()

def main():
    args = parse_args()
    if tuple(args.camera_res) != (128, 128):
        # Model expects 128x128 inputs; enforce to avoid shape mismatch
        print("camera_res must be 128 128 for this policy; overriding.")
        args.camera_res = [128, 128]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Env (demo_generation version; no fixed_order arg)
    env = GenesisStackingEnv(
        show_viewer=args.viewer,
        viewer_res=tuple(args.viewer_res),
        camera_res=tuple(args.camera_res),
        sim_dt=args.sim_dt,
        sim_substeps=args.sim_substeps,
    )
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

    # Support BC checkpoints (model_state_dict) and PPO checkpoints (agent_state with actor.*)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "agent_state" in checkpoint:
        actor_state = {k.replace("actor.", ""): v for k, v in checkpoint["agent_state"].items() if k.startswith("actor.")}
        missing, unexpected = model.load_state_dict(actor_state, strict=False)
        if missing:
            print(f"Warning: missing keys when loading actor from PPO ckpt: {missing}")
        if unexpected:
            print(f"Warning: unexpected keys when loading actor from PPO ckpt: {unexpected}")
    else:
        raise KeyError("Checkpoint missing model_state_dict/agent_state")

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
    
    writer = None
    if args.record_path:
        # Normalize record path: allow passing a directory or bare name
        rec_path = args.record_path
        is_dir_like = rec_path.endswith(os.sep) or os.path.isdir(rec_path)
        root, ext = os.path.splitext(rec_path)
        if is_dir_like or ext == "":
            # If a directory is given, build a filename
            dir_path = rec_path if is_dir_like else os.path.dirname(rec_path) or "."
            os.makedirs(dir_path, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            rec_path = os.path.join(dir_path, f"bc_eval_{timestamp}.mp4")
        else:
            os.makedirs(os.path.dirname(rec_path) or ".", exist_ok=True)
        writer = imageio.get_writer(rec_path, fps=args.record_fps)
        args.record_path = rec_path

    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        if writer is not None:
            frame = np.transpose(obs["image"], (1, 2, 0)).astype(np.uint8)
            writer.append_data(frame)
        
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
            
            # 1. Arm Smoothing
            if step == 0:
                smoothed_arm = action[:7]
                prev_action = action.copy()
            else:
                alpha = 0.2
                smoothed_arm = prev_action[:7] + alpha * (action[:7] - prev_action[:7])

            # 2. Gripper Heuristic
            GRAB_DIST = 0.13
            PLACE_DIST = 0.08
            dist_to_cube = dist_ee_to_cube[0]
            dist_to_pad = dist_cube_to_pad[0]
            
            if progress >= 3:
                grip_val = 0.04
            elif dist_to_cube > GRAB_DIST and progress <= 2:
                grip_val = 0.04
            elif dist_to_cube <= GRAB_DIST and progress <= 2:
                grip_val = 0.0
            elif dist_to_pad > PLACE_DIST:
                grip_val = 0.0
            else:
                grip_val = 0.04
            
            final_gripper = np.array([grip_val, grip_val])
            
            action = np.concatenate([smoothed_arm, final_gripper])
            prev_action = action.copy()
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs = next_obs
            if writer is not None:
                frame = np.transpose(obs["image"], (1, 2, 0)).astype(np.uint8)
                writer.append_data(frame)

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

    if writer is not None:
        writer.close()
        print(f"Saved video to {args.record_path} @ {args.record_fps} fps")

if __name__ == "__main__":
    main()
