import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stacking_ppo_env import GenesisStackingPPOEnv
from stacking_bc_model import StackingBCPolicy

def make_env(idx, run_name):
    def thunk():
        # Use CPU backend for parallel envs to avoid GPU context conflicts
        env = GenesisStackingPPOEnv(show_viewer=False, backend="cpu")
        return env
    return thunk

class PPOActorCritic(nn.Module):
    def __init__(self, actor, state_dim):
        super().__init__()
        self.actor = actor
        # Critic: State -> Value
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.log_std = nn.Parameter(torch.ones(1, 9) * -0.5) # Initial log std

    def get_value(self, state):
        return self.critic(state)

    def get_action_and_value(self, img, state, action=None):
        mean = self.actor(img, state)
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        
        if action is None:
            action = dist.sample()
            
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(state)
        
        return action, log_prob, entropy, value

def train_ppo(args):
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    run_name = f"ppo_ff_{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    
    # 1. Load BC Checkpoint (for initialization and stats)
    print(f"Loading BC checkpoint: {args.bc_ckpt}")
    ckpt = torch.load(args.bc_ckpt, map_location=device)
    stats = ckpt["stats"]
    
    # Move stats to device
    for k in stats:
        stats[k] = stats[k].to(device)
        
    # 2. Create Vector Envs
    print(f"Creating {args.num_envs} parallel environments...")
    envs = AsyncVectorEnv(
        [make_env(i, run_name) for i in range(args.num_envs)]
    )
    
    # 3. Create Model
    # Actor (BC Policy)
    actor = StackingBCPolicy(
        img_channels=3,
        state_dim=42,
        action_dim=9
    ).to(device)
    actor.load_state_dict(ckpt["model_state_dict"])
    
    # PPO Agent
    agent = PPOActorCritic(actor, state_dim=42).to(device)
    
    optimizer = optim.Adam([
        {'params': agent.actor.parameters(), 'lr': args.lr_actor},
        {'params': agent.critic.parameters(), 'lr': args.lr_critic},
        {'params': [agent.log_std], 'lr': args.lr_actor}
    ])

    # Optional resume
    start_update = 1
    global_step = 0
    if args.resume_ckpt is not None and os.path.exists(args.resume_ckpt):
        print(f"Resuming from {args.resume_ckpt}")
        data = torch.load(args.resume_ckpt, map_location=device)
        agent.load_state_dict(data["agent_state"])
        optimizer.load_state_dict(data["optimizer_state"])
        start_update = int(data.get("update", 1))
        global_step = int(data.get("global_step", 0))
        # If saved stats exist, overwrite
        if "stats" in data:
            stats = data["stats"]
            for k in stats:
                stats[k] = stats[k].to(device)
    
    # Storage
    obs_shape = (42,) # State only for critic
    action_shape = (9,)
    
    # Training Loop
    reward_history = []
    loss_history = []
    start_time = time.time()
    
    # Initial Obs
    next_obs, _ = envs.reset()
    
    print(f"Starting training for {args.num_updates} updates...")
    
    for update in range(start_update, args.num_updates + 1):
        # Storage for rollout
        states = []
        images = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []
        
        print(f"Update {update}/{args.num_updates}: Collecting rollout...")
        
        for step in range(args.num_steps):
            global_step += 1 * args.num_envs
            if step % 10 == 0:
                print(f"  Step {step}/{args.num_steps}", end="\r")
            
            # Prepare input
            # next_obs is a dict of stacked arrays: (B, 3, H, W)
            # We do NOT need to permute, it's already channel-first.
            img = torch.from_numpy(next_obs["image"]).float().to(device) / 255.0 # (B, 3, H, W)
            
            # Build state vector (same as BC)
            # We need to do this for the whole batch
            # Assuming next_obs contains stacked arrays
            
            joints = next_obs["joints"]
            ee_pos = next_obs["ee_pos"]
            ee_quat = next_obs["ee_quat"]
            cube_pos = next_obs["cube_pos"]
            cube_quat = next_obs["cube_quat"]
            pad_pos = next_obs["pad_pos"]
            pad_quat = next_obs["pad_quat"]
            target_id = next_obs["target_cube_id"].astype(int) # (B,)
            
            # Vectorized state construction
            B = args.num_envs
            target_pos = cube_pos[np.arange(B), target_id] # (B, 3)
            target_quat = cube_quat[np.arange(B), target_id] # (B, 4)
            
            vec_ee_to_cube = target_pos - ee_pos
            vec_cube_to_pad = pad_pos - target_pos
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
            
            success_count = next_obs.get("success_count", np.zeros(B))
            success_arr = success_count.reshape(B, 1).astype(np.float32)
            
            target_oh = np.zeros((B, 3), dtype=np.float32)
            target_oh[np.arange(B), target_id] = 1.0

            state_np = np.concatenate([
                joints, ee_pos, ee_quat, target_pos, target_quat, 
                pad_pos, pad_quat, vec_ee_to_cube, vec_cube_to_pad, 
                dist_ee_to_cube, dist_cube_to_pad, success_arr, target_oh
            ], axis=-1)
            
            state_t = torch.from_numpy(state_np).float().to(device)
            
            # Normalize State
            state_norm = (state_t - stats["state_mean"]) / stats["state_std"]
            
            # Get Action
            with torch.no_grad():
                action, log_prob, _, value = agent.get_action_and_value(img, state_norm)
                
            # Denormalize Action for Env
            action_np = action.cpu().numpy()
            action_env = action_np * stats["action_std"].cpu().numpy() + stats["action_mean"].cpu().numpy()
            
            # Step Env
            next_obs_new, reward, terminations, truncations, infos = envs.step(action_env)
            next_done = np.logical_or(terminations, truncations)
            
            # --- ACTION REPLACEMENT (CRITICAL FIX) ---
            # Handle Batched Info
            executed_actions = None
            if isinstance(infos, dict) and "executed_action" in infos:
                executed_actions = infos["executed_action"]
            elif isinstance(infos, (list, tuple)):
                if len(infos) > 0 and isinstance(infos[0], dict) and "executed_action" in infos[0]:
                    executed_actions = np.stack([info["executed_action"] for info in infos])
            
            if executed_actions is not None:
                for i in range(args.num_envs):
                    exec_act = executed_actions[i]
                    real_act = action_env[i]
                    
                    if not np.allclose(exec_act, real_act, atol=1e-4):
                        # Update Action Tensor
                        exec_act_t = torch.from_numpy(exec_act).float().to(device)
                        new_act_norm = (exec_act_t - stats["action_mean"]) / stats["action_std"]
                        action[i] = new_act_norm
                
                # Re-Compute Log Prob for Batch
                with torch.no_grad():
                    _, new_log_prob, _, _ = agent.get_action_and_value(img, state_norm, action=action)
                    log_prob = new_log_prob
            
            # Store
            states.append(state_norm)
            images.append(img)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(torch.tensor(reward).to(device).float())
            dones.append(torch.tensor(next_done).to(device).float())
            values.append(value.flatten())
            
            next_obs = next_obs_new
            
        # --- UPDATE ---
        # Compute Advantages (GAE)
        with torch.no_grad():
            # Prepare next state for bootstrap
            img = torch.from_numpy(next_obs["image"]).float().to(device) / 255.0
            
            # Re-compute state vector for next_obs (Copy-paste logic)
            joints = next_obs["joints"]
            ee_pos = next_obs["ee_pos"]
            ee_quat = next_obs["ee_quat"]
            cube_pos = next_obs["cube_pos"]
            cube_quat = next_obs["cube_quat"]
            pad_pos = next_obs["pad_pos"]
            pad_quat = next_obs["pad_quat"]
            target_id = next_obs["target_cube_id"].astype(int)
            
            B = args.num_envs
            target_pos = cube_pos[np.arange(B), target_id]
            target_quat = cube_quat[np.arange(B), target_id]
            vec_ee_to_cube = target_pos - ee_pos
            vec_cube_to_pad = pad_pos - target_pos
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
            success_count = next_obs.get("success_count", np.zeros(B))
            success_arr = success_count.reshape(B, 1).astype(np.float32)
            target_oh = np.zeros((B, 3), dtype=np.float32)
            target_oh[np.arange(B), target_id] = 1.0

            state_np = np.concatenate([
                joints, ee_pos, ee_quat, target_pos, target_quat, 
                pad_pos, pad_quat, vec_ee_to_cube, vec_cube_to_pad, 
                dist_ee_to_cube, dist_cube_to_pad, success_arr, target_oh
            ], axis=-1)
            
            state_t = torch.from_numpy(state_np).float().to(device)
            state_norm = (state_t - stats["state_mean"]) / stats["state_std"]
            
            next_value = agent.get_value(state_norm).reshape(1, -1)
            
            # GAE
            advantages = torch.zeros_like(torch.stack(rewards))
            lastgaelam = 0
            gamma = 0.99
            lam = 0.95
            
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - dones[t]
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t] # dones[t] is next_done for step t
                    nextvalues = values[t+1]
                
                # Note: rewards[t] is reward from step t. dones[t] is done AFTER step t.
                # nextvalues should be V(s_{t+1}).
                
                delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
                
            returns = advantages + torch.stack(values)
            
        # Flatten batches
        b_states = torch.stack(states).reshape(-1, 42)
        b_images = torch.stack(images).reshape(-1, 3, 128, 128)
        b_actions = torch.stack(actions).reshape(-1, 9)
        b_log_probs = torch.stack(log_probs).reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = torch.stack(values).reshape(-1)
        
        # Optimization
        b_inds = np.arange(args.num_steps * args.num_envs)
        clip_coef = 0.2
        ent_coef = args.ent_coef
        vf_coef = 0.5
        
        for epoch in range(4): # 4 epochs
            np.random.shuffle(b_inds)
            for start in range(0, len(b_inds), 128): # Batch size 128
                end = start + 128
                mb_inds = b_inds[start:end]
                
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_images[mb_inds], 
                    b_states[mb_inds], 
                    b_actions[mb_inds]
                )
                
                logratio = newlogprob - b_log_probs[mb_inds]
                ratio = logratio.exp()
                
                mb_advantages = b_advantages[mb_inds]
                # Normalize advantages
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                
                # Policy Loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value Loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                
                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        mean_reward = torch.stack(rewards).mean().item()
        print(f"Update {update}: Loss={loss.item():.4f}, Mean Reward={mean_reward:.4f}")
        writer.add_scalar("charts/reward", mean_reward, global_step)
        reward_history.append(mean_reward)
        loss_history.append(loss.item())
        
        # Save Checkpoint
        if update % 10 == 0 or update == args.num_updates:
            os.makedirs("checkpoints/ppo", exist_ok=True)
            save_path = f"checkpoints/ppo/ppo_ckpt_{update:05d}.pt"
            torch.save({
                "agent_state": agent.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "stats": stats,
                "update": update + 1,
                "global_step": global_step,
                "run_name": run_name,
                "args": vars(args),
            }, save_path)
            print(f"Saved checkpoint to {save_path}")

        # Save reward plot
        if len(reward_history) > 0:
            os.makedirs(os.path.dirname(args.reward_plot_path) or ".", exist_ok=True)
            plt.figure()
            plt.plot(range(len(reward_history)), reward_history, label="Mean reward")
            plt.xlabel("Update")
            plt.ylabel("Mean reward")
            plt.title("PPO Training Reward")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(args.reward_plot_path)
            print(f"Saved reward plot to {args.reward_plot_path}")

        if len(loss_history) > 0:
            os.makedirs(os.path.dirname(args.loss_plot_path) or ".", exist_ok=True)
            plt.figure()
            plt.plot(range(len(loss_history)), loss_history, label="Total loss")
            plt.xlabel("Update")
            plt.ylabel("Loss")
            plt.title("PPO Training Loss")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(args.loss_plot_path)
            print(f"Saved loss plot to {args.loss_plot_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc_ckpt", type=str, default="checkpoints/bc/bc_stacking.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_updates", type=int, default=100)
    parser.add_argument("--num_envs", type=int, default=2) # Parallel Envs
    parser.add_argument("--num_steps", type=int, default=128) # Steps per env
    parser.add_argument("--lr_actor", type=float, default=1e-5)
    parser.add_argument("--lr_critic", type=float, default=1e-3)
    parser.add_argument("--ent_coef", type=float, default=0.02, help="Entropy bonus coefficient")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Path to PPO checkpoint to resume")
    parser.add_argument("--reward_plot_path", type=str, default="checkpoints/ppo/reward_curve.png", help="Path to save reward curve plot")
    parser.add_argument("--loss_plot_path", type=str, default="checkpoints/ppo/loss_curve.png", help="Path to save loss curve plot")
    args = parser.parse_args()
    
    train_ppo(args)

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
