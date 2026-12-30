import argparse
import torch
import numpy as np
import os
import sys
import time

# Add root to path
# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from demo_generation.envs.genesis_stacking import GenesisStackingEnv
from stacking_bc_model import StackingBCPolicy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to PPO checkpoint")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load Env
    env = GenesisStackingEnv(show_viewer=True)
    
    # Load Policy
    # Note: PPO Actor is the same architecture as BC Policy
    policy = StackingBCPolicy(
        img_channels=3,
        state_dim=42,
        action_dim=9
    ).to(device)
    
    print(f"Loading checkpoint: {args.ckpt}")
    policy.load_state_dict(torch.load(args.ckpt, map_location=device))
    policy.eval()
    
    # Load Normalization Stats (Crucial!)
    # We look for the checkpoint in the local 'checkpoints/bc' folder
    bc_ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoints", "bc", "bc_stacking.pt")
    if os.path.exists(bc_ckpt_path):
        print(f"Loading normalization stats from {bc_ckpt_path}")
        bc_checkpoint = torch.load(bc_ckpt_path, map_location=device)
        stats = bc_checkpoint["stats"]
        state_mean = stats["state_mean"].to(device)
        state_std = stats["state_std"].to(device)
        action_mean = stats["action_mean"].to(device)
        action_std = stats["action_std"].to(device)
    else:
        print("ERROR: BC checkpoint not found for normalization stats!")
        return

    print("Starting evaluation...")
    
    # Initialize persistent state
    main.holding = False
    
    for ep in range(args.episodes):
        obs, _ = env.reset()
        main.holding = False # Reset per episode
        done = False
        step = 0
        
        while not done:
            # Prepare Input
            # obs["image"] is (3, 128, 128) already
            img = torch.from_numpy(obs["image"].copy()).float().unsqueeze(0).to(device) / 255.0
            
            # Construct State (Same as PPO script)
            state_vec = np.concatenate([
                obs["joints"],
                obs["ee_pos"], obs["ee_quat"],
                obs["cube_pos"].flatten(), obs["cube_quat"].flatten(),
                obs["pad_pos"], obs["pad_quat"],
                obs["goal"], # Wait, PPO script used goal? No, dataset uses relative vectors.
                # We need to reconstruct the EXACT state vector used in training.
                # Let's check stacking_bc_dataset.py logic again.
            ])
            
            # RECONSTRUCT STATE VECTOR (Must match training/stacking_bc_dataset.py)
            # 1. Joints (9)
            # 2. EE Pos (3), EE Quat (4)
            # 3. Target Cube Pos (3), Target Cube Quat (4)
            # 4. Pad Pos (3), Pad Quat (4)
            # 5. Vec EE to Cube (3)
            # 6. Vec Cube to Pad (3)
            # 7. Dist EE to Cube (1)
            # 8. Dist Cube to Pad (1)
            # 9. Success Count (1)
            # 10. Target ID One-Hot (3)
            
            # --- DYNAMIC TARGET SWAPPING ---
            # Find closest cube to EE
            dists = []
            for i in range(3):
                c_pos = obs["cube_pos"][i]
                d = np.linalg.norm(c_pos - obs["ee_pos"])
                dists.append(d)
            
            closest_id = np.argmin(dists)
            
            # OVERRIDE TARGET ID for State Vector
            # This tricks the policy to focus on the cube we are closest to/holding
            target_id = closest_id 
            
            target_pos = obs["cube_pos"][target_id].copy()
            
            # --- MANUAL OFFSET CORRECTION ---
            # User reported overshoot ("ahead"). Pull back by 2cm.
            target_pos[0] -= 0.02
            
            # --- VIRTUAL HOVER WAYPOINT ---
            # If we are not holding, and not aligned, aim HIGH.
            if not main.holding:
                target_quat = obs["cube_quat"][target_id] # Define quat for cube
                
                vec_xy = (target_pos - obs["ee_pos"])[:2]
                dist_xy = np.linalg.norm(vec_xy)
                
                # Debug Distance
                if step % 10 == 0:
                    print(f"DistXY: {dist_xy:.3f}, MinDist: {min(dists):.3f}")
                
                # If we are far in XY, aim 10cm above the cube.
                # Relaxed alignment check to 5cm (was 3cm)
                if dist_xy > 0.05:
                    target_pos[2] += 0.10
            
            # --- TARGET INJECTION (Transport Hack) ---
            # If we are holding, tell the policy the Target IS the Pad.
            # This makes it "Reach" for the Pad.
            else:
                # We are holding!
                # Set Target = Pad
                target_pos = obs["pad_pos"].copy()
                target_pos[2] += 0.05 # Aim slightly above pad to drop
                
                # We also need to update quat?
                # Let's keep the cube quat or use pad quat.
                target_quat = obs["pad_quat"]
            
            # Recalculate Vectors with the (potentially modified) target_pos
            vec_ee_to_cube = target_pos - obs["ee_pos"]
            # vec_cube_to_pad becomes 0 if target is pad?
            # vec_cube_to_pad = pad_pos - target_pos
            # If target is pad, this is 0.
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
            ]) # Total 42
            
            state_tensor = torch.from_numpy(state_vec).float().unsqueeze(0).to(device)
            
            # Normalize State
            state_tensor = (state_tensor - state_mean) / state_std
            
            # Inference
            with torch.no_grad():
                action_pred = policy(img, state_tensor)
                
            # Denormalize Action
            action = (action_pred * action_std + action_mean).cpu().numpy()[0]
            
            # --- HEURISTICS (State Machine) ---
            # We need a persistent state for 'holding'
            # Since this is a loop, we can use a variable defined outside.
            # But we are inside the loop. We need to initialize it before the loop.
            
            # (Note: I will inject the initialization in a separate edit or assume I can edit the whole loop)
            # Let's use a hack: attach it to the env or policy object if we can't edit outside.
            # Or just use a global/static variable pattern.
            if not hasattr(main, "holding"):
                main.holding = False
            
            GRAB_DIST = 0.06 # Tightened from 0.13 to prevent early closing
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
                    print("Grasping!")
            else:
                # We are holding. When to drop?
                if dist_ee_to_pad < PLACE_DIST + 0.05:
                    main.holding = False
                    print("Dropping at Pad!")
            
            # Action based on State
            if main.holding:
                grip_val = 0.0 # Close
            else:
                grip_val = 0.04 # Open
            
            # Override Gripper
            action[-2:] = grip_val
            
            # --- REMOVED ARM HEURISTICS ---
            # The action space is Joint Positions, not Cartesian.
            # We cannot simply set action[2] to lift.
            # We rely on the policy for arm movement.
            
            # Execute
            obs, reward, done, truncated, info = env.step(action)
            step += 1
            
            if step > 400:
                done = True
                
        print(f"Episode {ep+1} finished.")

if __name__ == "__main__":
    main()
