import argparse
import os
import sys
import time
import numpy as np
import torch
import imageio
import torch.nn.functional as F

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
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--viewer", action="store_true", help="Show viewer")
    parser.add_argument("--viewer_res", type=int, nargs=2, default=[1080, 720], help="Viewer resolution (width height)")
    parser.add_argument("--camera_res", type=int, nargs=2, default=[256, 256], help="Camera render resolution for policy/video (width height); will be downsampled to 128x128 for the model")
    parser.add_argument("--record_res", type=int, nargs=2, default=None, help="Optional output video resolution (width height); defaults to camera_res")
    parser.add_argument("--sim_dt", type=float, default=0.002, help="Physics timestep (seconds)")
    parser.add_argument("--sim_substeps", type=int, default=15, help="Physics substeps per action; lower = faster")
    parser.add_argument("--record_path", type=str, default="bc_eval_videos", help="Optional path to save rollout video (mp4/gif)")
    parser.add_argument("--record_fps", type=int, default=20, help="FPS for saved video")
    return parser.parse_args()

def main():
    args = parse_args()
    # Policy was trained on 128x128; we will downsample to this for inference even if render is larger.
    policy_res = (128, 128)
    if tuple(args.camera_res) != policy_res:
        print("Note: policy runs at 128x128; rendering at requested camera_res and downsampling for the model.")
    record_res = tuple(args.record_res) if args.record_res else tuple(args.camera_res)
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
        # Reset sticky grasp state each episode
        if hasattr(main, "holding"):
            main.holding = False
        if writer is not None:
            frame = np.transpose(obs["image"], (1, 2, 0)).astype(np.uint8)
            if frame.shape[1] != record_res[1] or frame.shape[0] != record_res[0]:
                frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
                frame_tensor = F.interpolate(frame_tensor, size=(record_res[1], record_res[0]), mode="bilinear", align_corners=False)
                frame = frame_tensor[0].permute(1, 2, 0).byte().numpy()
            writer.append_data(frame)
        
        print(f"Episode {ep+1}/{args.episodes} started...")
        
        while not done and step < args.max_steps:
            # Prepare input
            img = obs["image"]  # (3, H, W), uint8
            img_tensor = torch.from_numpy(img.copy()).float().unsqueeze(0).to(device) / 255.0
            if img_tensor.shape[-2:] != policy_res:
                img_tensor = F.interpolate(img_tensor, size=policy_res, mode="bilinear", align_corners=False)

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
                alpha = 0.25
                smoothed_arm = prev_action[:7] + alpha * (action[:7] - prev_action[:7])

            # 2. Gripper + grasp stability heuristic
            # Sticky grasp: once we close near a cube, keep closed until intentionally opened at pad.
            if not hasattr(main, "holding"):
                main.holding = False
            if not hasattr(main, "hold_steps"):
                main.hold_steps = 0

            GRAB_DIST_CLOSE = 0.12    # close aggressively when within 14cm
            GRAB_DIST_OPEN = 0.18     # definitely open when farther than this
            HEIGHT_TOL = 0.03         # allow more vertical slack when closing

            # Stage-aware placement distances
            # progress=0: placing first cube on pad
            # progress=1: stacking second cube on top of first
            # progress>=2: stacking third cube
            if progress <= 0.5:
                # First cube: tighter lateral and lower height to avoid high drop
                PLACE_DIST = 0.06
                min_place_height = 0.00
                max_place_height = 0.03
            elif progress <= 1.5:
                # Second cube: allow higher release to land on first cube
                PLACE_DIST = 0.08
                min_place_height = 0.05
                max_place_height = 0.12
            else:
                # Third cube: slightly higher band for stacking
                PLACE_DIST = 0.09
                min_place_height = 0.10
                max_place_height = 0.18

            dist_to_cube = dist_ee_to_cube[0]
            dist_to_pad = dist_cube_to_pad[0]
            height_over_cube = ee_pos[2] - target_pos[2]
            height_over_pad = ee_pos[2] - pad_pos[2]

            # Acquire: if close enough and not too far below cube top, close and latch
            if not main.holding:
                if dist_to_cube <= GRAB_DIST_CLOSE and height_over_cube >= -HEIGHT_TOL:
                    main.holding = True
                    main.hold_steps = 0
                elif dist_to_cube >= GRAB_DIST_OPEN:
                    main.holding = False

            # Track how long we've been holding to avoid never-releasing
            if main.holding:
                main.hold_steps += 1
            else:
                main.hold_steps = 0

            # Release when near pad; also fallback release if holding too long near pad
            near_pad = dist_to_pad <= PLACE_DIST
            height_ok = (height_over_pad >= min_place_height) and (height_over_pad <= max_place_height)
            timed_release = main.holding and main.hold_steps > 120 and dist_to_pad <= PLACE_DIST * 1.5
            should_release = main.holding and ((near_pad and height_ok) or timed_release)

            if should_release:
                grip_val = 0.04  # open to place
                main.holding = False
                main.hold_steps = 0
            elif main.holding:
                grip_val = 0.0   # keep closed during transport
            else:
                grip_val = 0.04  # open while searching

            final_gripper = np.array([grip_val, grip_val])
            
            action = np.concatenate([smoothed_arm, final_gripper])
            prev_action = action.copy()
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs = next_obs
            if writer is not None:
                frame = np.transpose(obs["image"], (1, 2, 0)).astype(np.uint8)
                if frame.shape[1] != record_res[1] or frame.shape[0] != record_res[0]:
                    frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
                    frame_tensor = F.interpolate(frame_tensor, size=(record_res[1], record_res[0]), mode="bilinear", align_corners=False)
                    frame = frame_tensor[0].permute(1, 2, 0).byte().numpy()
                writer.append_data(frame)

            # Success only when env signals termination (final stack complete)
            progress = float(obs.get("success_count", 0))
            if terminated:
                print(f"Episode {ep+1}: SUCCESS (progress={progress:.0f})")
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
