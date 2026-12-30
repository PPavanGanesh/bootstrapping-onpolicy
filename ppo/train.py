import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys
import time
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
import datetime

# FORCE EGL for headless rendering/init stability
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"

# Add root to path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env import GenesisStackingPPOEnv
from model import StackingBCPolicy

# Simple Running Mean Std for Online Normalization
class RunningMeanStd:
    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, 'float64')
        self.var = np.ones(shape, 'float64')
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count

class Agent(nn.Module):
    def __init__(self, device, action_dim):
        super().__init__()
        # Increased state_dim to 43 (added stage_id)
        self.state_dim = 43
        self.actor = StackingBCPolicy(img_channels=3, state_dim=self.state_dim, action_dim=action_dim).to(device)
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        ).to(device)
        self.log_std = nn.Parameter(torch.zeros(action_dim, device=device)) # Learnable std
        
    def get_value(self, img, state):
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, default="training/checkpoints_curriculum")
    parser.add_argument("--num_updates", type=int, default=500)
    parser.add_argument("--num_steps", type=int, default=512) # Steps per rollout
    parser.add_argument("--lr_actor", type=float, default=3e-4) 
    parser.add_argument("--lr_critic", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_coef", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.001)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda", help="Device must be cuda for speed")
    parser.add_argument("--lr_decay", action="store_true", help="Linearly decay LR over training")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    parser.add_argument("--resume_path", type=str, default="", help="Path to checkpoint to resume from")
    parser.add_argument("--sim_backend", type=str, default="cpu", choices=["cpu", "cuda"], help="Physics backend: cpu is faster for small scenes")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments for vectorized training")
    parser.add_argument("--max_episode_steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--start_stage", type=int, default=1, help="Initial Curriculum Stage")
    parser.add_argument("--fixed_stage", action="store_true", help="Disable curriculum updates and keep stage fixed")
    args = parser.parse_args()

    # Model training device
    if args.device.lower() == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device not available. Please enable GPU to run.")
    device = torch.device(args.device)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    
    # Env
    env = GenesisStackingPPOEnv(
        show_viewer=False, 
        backend=args.sim_backend,
        max_episode_steps=args.max_episode_steps,
        skill_stage=args.start_stage,
        n_envs=args.num_envs
    )
    action_dim = env.action_space.shape[0]
    state_dim = 43 # UPDATED
    print(f"Environment initialized. Action Dim: {action_dim}. State Dim: {state_dim}. Num Envs: {args.num_envs}")

    # Model 
    agent = Agent(device, action_dim).to(device)
    
    # Optimizers
    optimizer = optim.Adam([
        {'params': agent.actor.parameters(), 'lr': args.lr_actor},
        {'params': agent.critic.parameters(), 'lr': args.lr_critic},
        {'params': [agent.log_std], 'lr': args.lr_actor}
    ], eps=1e-5)
    
    # Normalization
    state_rms = RunningMeanStd(shape=(state_dim,))
    
    # TensorBoard
    run_name = f"ppo_curriculum_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if args.fixed_stage:
        run_name += f"_stage{args.start_stage}"
        
    writer = SummaryWriter(f"runs/{run_name}")
    print(f"Logging to runs/{run_name}")
    
    print("Starting PPO Training (Curriculum)...")
    
    global_step = 0
    start_time = time.time()
    best_mean_reward = -float("inf")
    start_update = 1
    
    # Resume Logic
    if args.resume:
        ckpt_path = args.resume_path or os.path.join(args.ckpt_dir, "ppo_curriculum_latest.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            agent.actor.load_state_dict(ckpt["actor"])
            agent.critic.load_state_dict(ckpt["critic"])
            agent.log_std.data.copy_(ckpt["log_std"].to(device))
            optimizer.load_state_dict(ckpt["optimizer"])
            state_rms.mean = ckpt.get("rms_mean", state_rms.mean)
            state_rms.var = ckpt.get("rms_var", state_rms.var)
            state_rms.count = ckpt.get("rms_count", state_rms.count)
            best_mean_reward = ckpt.get("best_mean_reward", best_mean_reward)
            global_step = ckpt.get("global_step", global_step)
            start_update = ckpt.get("update", 0) + 1
            print(f"Resumed from {ckpt_path} at update {start_update - 1}, step {global_step}")
        else:
            print(f"Resume requested but checkpoint not found at {ckpt_path}. Starting fresh.")
    
    obs, _ = env.reset()
    
    for update in range(start_update, args.num_updates + 1):
        # Update Curriculum
        if not args.fixed_stage:
            env.update_curriculum(global_step)
        else:
            # Force current stage to be the start stage (optional safety, or assume init was enough)
            # Init was enough, but let's confirm in logs.
            pass
        
        # Annealing LR
        if args.lr_decay:
            frac = 1.0 - (update - 1) / float(args.num_updates)
            optimizer.param_groups[0]["lr"] = args.lr_actor * frac
            optimizer.param_groups[2]["lr"] = args.lr_actor * frac
            optimizer.param_groups[1]["lr"] = args.lr_critic * frac
        
        # Storage buffers
        b_obs = []
        b_imgs = []
        b_actions = []
        b_logprobs = []
        b_rewards = []
        b_dones = []
        b_values = []
        
        # Logging accumulators
        ep_infos = []
        
        # Rollout
        for step in range(args.num_steps):
            global_step += args.num_envs
            
            img = torch.from_numpy(obs["image"].copy()).float().to(device) / 255.0
            
            # Construct State Vector (43 dim)
            target_ids = obs["target_cube_id"].astype(int) # (N,)
            
            # Simple indexing for stage 0 (cube 0)
            # In curriculum env, target is usually 0.
            target_id_scalar = 0 
            
            target_pos = obs["cube_pos"][target_id_scalar] # (N, 3)
            target_quat = obs["cube_quat"][target_id_scalar] # (N, 4)
            vec_ee_to_cube = target_pos - obs["ee_pos"]
            vec_cube_to_pad = obs["pad_pos"] - target_pos
            
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True) # (N, 1)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
            
            success_arr = obs["success_count"].reshape(-1, 1).astype(np.float32)
            target_oh = np.zeros((args.num_envs, 3), dtype=np.float32)
            target_oh[:, target_id_scalar] = 1.0
            
            stage_id_arr = obs["stage_id"].reshape(-1, 1).astype(np.float32)

            state_vec = np.concatenate([
                obs["joints"], # (N, 9)
                obs["ee_pos"], obs["ee_quat"],
                target_pos, target_quat,
                obs["pad_pos"], obs["pad_quat"],
                vec_ee_to_cube, vec_cube_to_pad,
                dist_ee_to_cube, dist_cube_to_pad,
                success_arr, target_oh,
                stage_id_arr # Added stage
            ], axis=1) # (N, 43)
            
            # Update Normalization
            state_rms.update(state_vec) 
            
            # Normalize
            state_norm = (state_vec - state_rms.mean) / np.sqrt(state_rms.var + 1e-8)
            state_tensor = torch.from_numpy(state_norm).float().to(device) # (N, 43)
            
            # Get Action
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(img, state_tensor)
                
            next_obs, reward, done, truncated, info = env.step(action.cpu().numpy())
            
            # Process info logging (extend list)
            # info contains batched reward details. We want to log mean of them.
            # Convert info dict of arrays to list of dicts or just aggregate here.
            # Efficient: Aggregate per rollout
            ep_infos.append(info)
            
            # Store
            b_obs.append(state_tensor)
            b_imgs.append(img)
            b_actions.append(action)
            b_logprobs.append(logprob)
            b_rewards.append(reward)
            b_dones.append(done)
            b_values.append(value)
            
            obs = next_obs
            
            # Sync Reset
            if np.all(done): 
                obs, _ = env.reset()
                 
        # Compute Advantages (GAE)
        with torch.no_grad():
            img = torch.from_numpy(obs["image"].copy()).float().to(device) / 255.0
            
            # Next State Construction
            target_pos = obs["cube_pos"][target_id_scalar]
            target_quat = obs["cube_quat"][target_id_scalar]
            vec_ee_to_cube = target_pos - obs["ee_pos"]
            vec_cube_to_pad = obs["pad_pos"] - target_pos
            dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True)
            dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
            success_arr = obs["success_count"].reshape(-1, 1).astype(np.float32)
            target_oh = np.zeros((args.num_envs, 3), dtype=np.float32)
            target_oh[:, target_id_scalar] = 1.0
            stage_id_arr = obs["stage_id"].reshape(-1, 1).astype(np.float32)
            
            start_vec_next = np.concatenate([
                obs["joints"], obs["ee_pos"], obs["ee_quat"],
                target_pos, target_quat, obs["pad_pos"], obs["pad_quat"],
                vec_ee_to_cube, vec_cube_to_pad, dist_ee_to_cube, dist_cube_to_pad,
                success_arr, target_oh, stage_id_arr
            ], axis=1)
            
            state_norm_next = (start_vec_next - state_rms.mean) / np.sqrt(state_rms.var + 1e-8)
            state_tensor_next = torch.from_numpy(state_norm_next).float().to(device)
            next_value = agent.get_value(img, state_tensor_next) 
            
            advantages = torch.zeros((args.num_steps, args.num_envs), device=device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextval = next_value.squeeze(-1) 
                else:
                    nextval = b_values[t+1].squeeze(-1)
                    
                mask = 1.0 - torch.tensor(b_dones[t], device=device).float()
                rew = torch.tensor(b_rewards[t], device=device).float()
                curr_val = b_values[t].squeeze(-1)
                
                delta = rew + args.gamma * nextval * mask - curr_val
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * mask * lastgaelam
                
            returns = advantages + torch.stack(b_values).view(args.num_steps, args.num_envs)
            
        # Flatten
        b_obs = torch.cat(b_obs)
        b_imgs = torch.cat(b_imgs)
        b_actions = torch.cat(b_actions)
        b_logprobs = torch.cat(b_logprobs)
        b_advantages = advantages.view(-1)
        b_returns = returns.view(-1)
        b_values = torch.cat(b_values).view(-1)
        
        # PPO Update
        b_inds = np.arange(args.num_steps)
        clipfracs = []
        
        for epoch in range(args.epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.num_steps, args.batch_size):
                end = start + args.batch_size
                mb_inds = b_inds[start:end]
                
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_imgs[mb_inds], 
                    b_obs[mb_inds], 
                    b_actions[mb_inds]
                )
                
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()
                
                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                
                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        # Logging
        mean_reward = np.mean(b_rewards)
        mean_value = b_values.mean().item()
        
        # Detailed Reward Logging
        # ep_infos is list of dicts. Keys: r_reach, r_lift ... (each is (N,))
        # Aggregate mean per key
        reward_keys = ["r_reach", "r_lift", "r_grasp", "r_success", "r_drop", "r_fail", "r_time", "stage_id"]
        stats = {k: [] for k in reward_keys}
        for info in ep_infos:
            for k in reward_keys:
                if k in info:
                    stats[k].append(info[k])
        
        for k in reward_keys:
            if stats[k]:
                val = np.mean(np.concatenate(stats[k]))
                writer.add_scalar(f"rewards/{k}", val, global_step)

        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("rewards/mean_reward", mean_reward, global_step)
        
        # Helper to safely get mean of a stat
        def get_stat_mean(name):
            if name in stats and stats[name]:
                return np.mean(np.concatenate(stats[name]))
            return 0.0

        r_reach = get_stat_mean("r_reach")
        r_lift  = get_stat_mean("r_lift")
        r_grasp = get_stat_mean("r_grasp")
        r_time  = get_stat_mean("r_time")
        cur_stage = get_stat_mean("stage_id")

        print(f"Update {update}/{args.num_updates} | Step {global_step} | "
              f"Rw: {mean_reward:.4f} | Rch: {r_reach:.4f} | Lft: {r_lift:.4f} | Grp: {r_grasp:.4f} | Tm: {r_time:.4f} | "
              f"Stg: {cur_stage:.1f}")
        
        # Checkpoint
        checkpoint = {
            "actor": agent.actor.state_dict(),
            "critic": agent.critic.state_dict(),
            "log_std": agent.log_std.detach().cpu(),
            "rms_mean": state_rms.mean,
            "rms_var": state_rms.var,
            "rms_count": state_rms.count,
            "update": update,
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "best_mean_reward": best_mean_reward,
        }

        # 1. Save Latest (Always)
        latest_path = os.path.join(args.ckpt_dir, "ppo_curriculum_latest.pt")
        torch.save(checkpoint, latest_path)

        # 2. Save Periodic (Every 10 updates)
        if update % 10 == 0:
            str_up = str(update).zfill(4)
            periodic_path = os.path.join(args.ckpt_dir, f"ppo_curriculum_step{str_up}.pt")
            torch.save(checkpoint, periodic_path)
            
        # 3. Save Overall Best
        if mean_reward > best_mean_reward:
            best_mean_reward = mean_reward
            best_path = os.path.join(args.ckpt_dir, "ppo_curriculum_best.pt")
            torch.save(checkpoint, best_path)
            
        # 4. Save Best Per Stage
        # Initialize trackers if not present
        if not hasattr(main, "best_stage_rewards"):
            main.best_stage_rewards = {1: -float("inf"), 2: -float("inf"), 3: -float("inf")}
            
        # Determine dominant stage
        dom_stage = int(round(cur_stage)) # stage_id is float mean, round to nearest int
        if dom_stage in [1, 2, 3]:
            if mean_reward > main.best_stage_rewards[dom_stage]:
                main.best_stage_rewards[dom_stage] = mean_reward
                stage_path = os.path.join(args.ckpt_dir, f"ppo_curriculum_best_stage{dom_stage}.pt")
                torch.save(checkpoint, stage_path)
                print(f"  >> New Best Model for Stage {dom_stage} (Reward: {mean_reward:.4f}) saved.")

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
