import argparse
import os

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import yaml

from stacking_bc_dataset import StackingNpzDataset
from stacking_bc_model import StackingBCPolicy


def parse_args():
    parser = argparse.ArgumentParser("Train BC policy on Genesis stacking demos")
    parser.add_argument(
        "--config",
        type=str,
        default="config/bc_train.yaml",
        help="Path to YAML config for training",
    )
    # Optional CLI overrides (all default to None so YAML takes precedence)
    parser.add_argument("--demo_root", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_episodes", type=int, default=None)
    args = parser.parse_args()

    # Load YAML defaults
    cfg = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}

    def pick(name, default):
        val = getattr(args, name)
        return val if val is not None else cfg.get(name, default)

    return argparse.Namespace(
        demo_root=pick("demo_root", "demos/genesis_dataset"),
        batch_size=pick("batch_size", 512),
        epochs=pick("epochs", 50),
        lr=pick("lr", 1e-4),
        device=pick("device", "cuda"),
        save_path=pick("save_path", "checkpoints/bc/bc_stacking.pt"),
        num_workers=pick("num_workers", 16),
        max_episodes=pick("max_episodes", None),
    )


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare loss log file alongside checkpoints
    ckpt_dir = os.path.dirname(args.save_path)
    os.makedirs(ckpt_dir, exist_ok=True)
    loss_log_path = os.path.join(ckpt_dir, "loss_log.txt")
    loss_log_f = open(loss_log_path, "w")
    loss_log_f.write("epoch,train_loss,val_loss\n")
    loss_log_f.flush()

    # === Dataset & loaders ===
    train_ds = StackingNpzDataset(
        root_dir=args.demo_root, split="train", train_ratio=0.9, max_episodes=args.max_episodes
    )
    val_ds = StackingNpzDataset(
        root_dir=args.demo_root, split="val", train_ratio=0.9, max_episodes=args.max_episodes,
        stats=train_ds.stats
    )
    print(
        f"Dataset -> train episodes: {len(train_ds.files)}, val episodes: {len(val_ds.files)}, "
        f"train samples: {len(train_ds)}, val samples: {len(val_ds)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    # === Model ===
    model = StackingBCPolicy(
        img_channels=3,
        state_dim=train_ds.state_dim,
        action_dim=train_ds.action_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # ----- Train -----
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            # Skip if batch missing expected keys
            if not all(k in batch for k in ["image", "state", "action"]):
                continue
            img = batch["image"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)

            pred = model(img, state)
            loss = F.mse_loss(pred, action)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if num_batches % 100 == 0:
                print(f"Epoch {epoch}: Batch {num_batches}, Loss: {loss.item():.6f}")

        avg_train_loss = total_loss / max(1, num_batches)

        # ----- Validation -----
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.inference_mode():
            for batch in val_loader:
                if not all(k in batch for k in ["image", "state", "action"]):
                    continue
                img = batch["image"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True)
                action = batch["action"].to(device, non_blocking=True)

                pred = model(img, state)
                loss = F.mse_loss(pred, action)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(1, val_batches)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}, "
            f"samples={len(train_ds)}"
        )
        # Log to file
        loss_log_f.write(f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f}\n")
        loss_log_f.flush()

        # Save checkpoint each epoch
        ckpt_path = os.path.splitext(args.save_path)[0] + f"_epoch{epoch:03d}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "stats": train_ds.stats,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            },
            ckpt_path,
        )
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "stats": train_ds.stats,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                },
                args.save_path,
            )
            print(f"  -> Saved best model to {args.save_path}")

    print("Training finished.")
    loss_log_f.close()


if __name__ == "__main__":
    main()
