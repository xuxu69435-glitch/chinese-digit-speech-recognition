from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .data import create_dataloaders
from .model import build_model
from .utils import get_device, load_config, resolve_path, set_seed


def token_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_token_id: int,
) -> tuple[int, int]:
    preds = logits.argmax(dim=-1)
    mask = targets.ne(pad_token_id)
    correct = preds.eq(targets).logical_and(mask).sum().item()
    total = mask.sum().item()
    return int(correct), int(total)


def run_train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    pad_token_id: int,
    accumulation_steps: int = 1,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0
    accumulation_steps = max(1, accumulation_steps)

    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(dataloader, desc="Training"), start=1):
        mel_specs = batch["mel_specs"].to(device).permute(0, 2, 1)  # [B, F, T]
        mel_lengths = batch["mel_spec_lengths"].to(device)
        tokens = batch["token_ids"].to(device)
        token_lengths = batch["token_lengths"].to(device)

        y_input = tokens[:, :-1]
        y_target = tokens[:, 1:]
        y_lengths = torch.clamp(token_lengths - 1, min=1)

        logits = model(mel_specs, mel_lengths, y_input, y_lengths)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y_target.reshape(-1))
        (loss / accumulation_steps).backward()

        if step % accumulation_steps == 0 or step == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        correct, total = token_accuracy(logits, y_target, pad_token_id)
        correct_tokens += correct
        total_tokens += total

    avg_loss = total_loss / max(len(dataloader), 1)
    avg_acc = correct_tokens / total_tokens if total_tokens else 0.0
    return avg_loss, avg_acc


@torch.no_grad()
def run_validation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_token_id: int,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0

    for batch in tqdm(dataloader, desc="Validating"):
        mel_specs = batch["mel_specs"].to(device).permute(0, 2, 1)  # [B, F, T]
        mel_lengths = batch["mel_spec_lengths"].to(device)
        tokens = batch["token_ids"].to(device)
        token_lengths = batch["token_lengths"].to(device)

        y_input = tokens[:, :-1]
        y_target = tokens[:, 1:]
        y_lengths = torch.clamp(token_lengths - 1, min=1)

        logits = model(mel_specs, mel_lengths, y_input, y_lengths)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y_target.reshape(-1))

        total_loss += loss.item()
        correct, total = token_accuracy(logits, y_target, pad_token_id)
        correct_tokens += correct
        total_tokens += total

    avg_loss = total_loss / max(len(dataloader), 1)
    avg_acc = correct_tokens / total_tokens if total_tokens else 0.0
    return avg_loss, avg_acc


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    val_acc: float,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "config": config,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Chinese digit ASR model.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    config_dir = config_path.parent

    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)

    device = get_device(config["training"].get("device", "auto"))
    print(f"Using device: {device}")

    train_loader, val_loader = create_dataloaders(config, config_dir=config_dir)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_model(config).to(device)
    pad_token_id = int(config["model"].get("pad_token_id", 0))
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    num_epochs = int(config["training"]["num_epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1), eta_min=1e-6)

    checkpoint_dir = resolve_path(
        config["training"].get("checkpoint_dir", "checkpoints"),
        config_dir,
    )
    log_dir = resolve_path(config["training"].get("log_dir", "runs/audio_seq2seq"), config_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    best_acc = -1.0
    save_interval = int(config["training"].get("save_interval", 5))
    eval_interval = int(config["training"].get("eval_interval", 1))
    grad_clip = float(config["training"].get("grad_clip", 1.0))
    accumulation_steps = int(config["training"].get("accumulation_steps", 1))

    try:
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            train_loss, train_acc = run_train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                grad_clip,
                pad_token_id,
                accumulation_steps=accumulation_steps,
            )
            print(f"Train Loss: {train_loss:.4f}, Train Token Acc: {train_acc:.4f}")

            if epoch % eval_interval == 0:
                val_loss, val_acc = run_validation(
                    model,
                    val_loader,
                    criterion,
                    device,
                    pad_token_id,
                )
                print(f"Val Loss: {val_loss:.4f}, Val Token Acc: {val_acc:.4f}")
                writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
                writer.add_scalars("TokenAccuracy", {"train": train_acc, "val": val_acc}, epoch)

                if val_acc > best_acc:
                    best_acc = val_acc
                    save_checkpoint(
                        checkpoint_dir / "best_model.pt",
                        model,
                        optimizer,
                        epoch,
                        val_loss,
                        val_acc,
                        config,
                    )
                    print(f"Saved best checkpoint: {checkpoint_dir / 'best_model.pt'}")

                if save_interval > 0 and epoch % save_interval == 0:
                    save_checkpoint(
                        checkpoint_dir / f"model_epoch_{epoch}.pt",
                        model,
                        optimizer,
                        epoch,
                        val_loss,
                        val_acc,
                        config,
                    )

            scheduler.step()
            print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
    finally:
        writer.close()

    print(f"\nTraining complete. Best validation token accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
