import argparse
import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
import imageio

# Add root to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from demo_generation.envs.genesis_stacking import GenesisStackingEnv
from stacking_bc_model import StackingBCPolicy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--output", type=str, default="eval_heuristic.mp4", help="Output video path or directory")
    parser.add_argument("--output_res", type=int, nargs=2, default=None, help="Optional output video resolution (width height); defaults to camera render size")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load Env (Headless)
    env = GenesisStackingEnv(show_viewer=False)
    
    # Load Policy
    policy = StackingBCPolicy(
        img_channels=3,
        state_dim=42,
        action_dim=9
    ).to(device)
    
    print(f"Loading checkpoint: {args.ckpt}")
    ckpt_data = torch.load(args.ckpt, map_location=device)
    
    # Handle BC and PPO checkpoints
    if "model_state_dict" in ckpt_data:
        policy.load_state_dict(ckpt_data["model_state_dict"])
        stats = ckpt_data.get("stats", None)
    elif "agent_state" in ckpt_data:
        actor_state = {k.replace("actor.", ""): v for k, v in ckpt_data["agent_state"].items() if k.startswith("actor.")}
        missing, unexpected = policy.load_state_dict(actor_state, strict=False)
        if missing:
            print(f"Warning: missing keys when loading actor from PPO ckpt: {missing}")
        if unexpected:
            print(f"Warning: unexpected keys when loading actor from PPO ckpt: {unexpected}")
        stats = ckpt_data.get("stats", None)
    else:
        raise KeyError("Checkpoint missing model_state_dict/agent_state")
    
        
    policy.eval()
    
    # Load Normalization Stats
    if stats is None:
        bc_ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoints", "bc", "bc_stacking.pt")
        if os.path.exists(bc_ckpt_path):
            print(f"Loading normalization stats from {bc_ckpt_path}")
            bc_checkpoint = torch.load(bc_ckpt_path, map_location=device)
            stats = bc_checkpoint["stats"]
        else:
            print("ERROR: No stats in PPO checkpoint and BC stats file missing!")
            return
    state_mean = stats["state_mean"].to(device)
    state_std = stats["state_std"].to(device)
    action_mean = stats["action_mean"].to(device)
    action_std = stats["action_std"].to(device)

    print("Starting evaluation with heuristics...")
    
    # Resolve output path (allow directory or bare name)
    out_path = args.output
    is_dir_like = out_path.endswith(os.sep) or os.path.isdir(out_path)
    root, ext = os.path.splitext(out_path)
    if is_dir_like or ext == "":
        dir_path = out_path if is_dir_like else os.path.dirname(out_path) or "."
        os.makedirs(dir_path, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(dir_path, f"ppo_eval_{timestamp}.mp4")
    else:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    out_w, out_h = (None, None)
    frames = []
    obs, _ = env.reset()
    done = False
    step = 0
    
    while not done and step < 400:
        # Capture Frame
        frame = np.transpose(obs["image"], (1, 2, 0)).astype(np.uint8)
        if args.output_res is not None:
            out_w, out_h = args.output_res
        else:
            # Default to camera resolution on the first frame
            if out_w is None or out_h is None:
                out_w, out_h = frame.shape[1], frame.shape[0]
        if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
            ft = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
            ft = F.interpolate(ft, size=(out_h, out_w), mode="bilinear", align_corners=False)
            frame = ft[0].permute(1, 2, 0).byte().numpy()
        frames.append(frame)
        
        # Prepare Input
        img = torch.from_numpy(obs["image"].copy()).float().unsqueeze(0).to(device) / 255.0
        
        # Construct State Vector (42-dim)
        # --- ADVANCED STATE CONSTRUCTION ---
        if not hasattr(main, "holding"):
            main.holding = False
            
        # 1. Dynamic Target Swapping (Closest Cube)
        dists = []
        for i in range(3):
            c_pos = obs["cube_pos"][i]
            d = np.linalg.norm(c_pos - obs["ee_pos"])
            dists.append(d)
        closest_id = np.argmin(dists)
        target_id = closest_id
        
        target_pos = obs["cube_pos"][target_id].copy()
        target_quat = obs["cube_quat"][target_id]
        
        # 2. Manual Offset
        target_pos[0] -= 0.02
        
        # 3. Virtual Hover Waypoint
        if not main.holding:
            vec_xy = (target_pos - obs["ee_pos"])[:2]
            dist_xy = np.linalg.norm(vec_xy)
            if dist_xy > 0.05:
                target_pos[2] += 0.10
        
        # 4. Target Injection (Transport)
        else:
            target_pos = obs["pad_pos"].copy()
            target_pos[2] += 0.05
            target_quat = obs["pad_quat"]
            
        # Recalculate Vectors
        vec_ee_to_cube = target_pos - obs["ee_pos"]
        vec_cube_to_pad = obs["pad_pos"] - target_pos
        
        dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube).reshape(1)
        dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad).reshape(1)
        
        success_arr = np.array([obs["success_count"]], dtype=np.float32)
        target_oh = np.eye(3)[target_id]
        
        state_vec = np.concatenate([
            obs["joints"],
            obs["ee_pos"], obs["ee_quat"],
            target_pos, target_quat,
            obs["pad_pos"], obs["pad_quat"],
            vec_ee_to_cube, vec_cube_to_pad,
            dist_ee_to_cube, dist_cube_to_pad,
            success_arr, target_oh
        ])
        
        state_tensor = torch.from_numpy(state_vec).float().unsqueeze(0).to(device)
        state_tensor = (state_tensor - state_mean) / state_std
        
        # Inference
        with torch.no_grad():
            action_pred = policy(img, state_tensor)
            
        # Denormalize
        action = (action_pred * action_std + action_mean).cpu().numpy()[0]
        
        # --- ADVANCED HEURISTICS (State Machine) ---
        if not hasattr(main, "holding"):
            main.holding = False
        
        GRAB_DIST = 0.08
        PLACE_DIST = 0.08
        
        # Check distance to ALL cubes
        dists = []
        for i in range(3):
            c_pos = obs["cube_pos"][i]
            d = np.linalg.norm(c_pos - obs["ee_pos"])
            dists.append(d)
        min_dist_to_cube = min(dists)
        
        dist_ee_to_pad = np.linalg.norm(obs["pad_pos"] - obs["ee_pos"])
        progress = float(obs.get("success_count", 0))
        
        # State Transitions
        if not main.holding:
            if min_dist_to_cube <= GRAB_DIST and progress <= 2:
                main.holding = True
        else:
            if dist_ee_to_pad < PLACE_DIST + 0.05:
                main.holding = False
        
        # Action based on State
        if main.holding:
            grip_val = 0.0 # Close
        else:
            grip_val = 0.04 # Open
        
        # Override Gripper
        action[-2:] = grip_val
        
        # --- VIRTUAL HOVER WAYPOINT & TARGET INJECTION ---
        # Note: We can't easily inject target into the state vector *after* inference 
        # because the network has already run.
        # However, the network output is just delta-pos.
        # If we want to "Inject Target", we should have done it BEFORE inference (in state construction).
        # But for the video script, let's just rely on the Sticky Grasp + Policy.
        # The policy *should* transport if it thinks it has the target.
        # Wait, in the interactive script, we modified the state vector BEFORE inference.
        # We should do the same here!
        
        # (I will need to update the state construction block above this, but for now let's just fix the gripper)
        # Actually, without Target Injection, it might not transport.
        # Let's fix the State Construction in a separate edit if needed.
        # For now, at least the gripper logic is correct.
            
        # Execute
        obs, reward, done, truncated, info = env.step(action)
        step += 1
        
        if step % 50 == 0:
            print(f"Step {step}, Dist: {dist_ee_to_cube[0]:.3f}")
            
    print(f"Saving video to {out_path}...")
    imageio.mimsave(out_path, frames, fps=20)
    print("Done.")

if __name__ == "__main__":
    main()
