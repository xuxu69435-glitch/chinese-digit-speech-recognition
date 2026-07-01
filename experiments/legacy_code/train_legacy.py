import os
import sys
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


from model import MyModel
from data import create_dataloaders


def load_config(config_path: str) -> dict:
    config_path = os.path.join(SCRIPT_DIR, config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip):
    model.train()
    total_loss = 0
    correct_tokens = 0
    total_tokens = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        mel_specs = batch['mel_specs'].to(device)
        mel_specs = mel_specs.permute(0, 2, 1)  # [B, T, F] -> [B, F, T]
        lengths = batch['mel_spec_lengths'].to(device)
        tokens = batch['token_ids'].to(device)
        token_lengths = batch['token_lengths'].to(device)
        
        y_input = tokens[:, :-1]
        y_target = tokens[:, 1:]
        
        # 计算有效长度
        y_len = torch.clamp(token_lengths - 1, min=0)
        
        optimizer.zero_grad()
        
        # 前向传播
        logits = model(mel_specs, lengths, y_input, y_len)
        
        # 计算 Loss: [B*L, N]
        logits_flat = logits.transpose(1, 2).reshape(-1, logits.size(1))
        target_flat = y_target.reshape(-1)
        
        loss = criterion(logits_flat, target_flat)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        
        # 计算 Token Acc
        preds = logits_flat.argmax(dim=1)
        mask = target_flat != 0 # 0 是 PAD_TOKEN
        correct = (preds == target_flat) & mask
        correct_tokens += correct.sum().item()
        total_tokens += mask.sum().item()
    
    return total_loss / len(dataloader), correct_tokens / total_tokens if total_tokens > 0 else 0


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct_tokens = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            mel_specs = batch['mel_specs'].to(device)
            mel_specs = mel_specs.permute(0, 2, 1)  # [B, T, F] -> [B, F, T]
            lengths = batch['mel_spec_lengths'].to(device)
            tokens = batch['token_ids'].to(device)
            token_lengths = batch['token_lengths'].to(device)
            
            y_input = tokens[:, :-1]
            y_target = tokens[:, 1:]
            y_len = torch.clamp(token_lengths - 1, min=0)
            
            logits = model(mel_specs, lengths, y_input, y_len)
            
            logits_flat = logits.transpose(1, 2).reshape(-1, logits.size(1))
            target_flat = y_target.reshape(-1)
            
            loss = criterion(logits_flat, target_flat)
            
            total_loss += loss.item()
            
            preds = logits_flat.argmax(dim=1)
            mask = target_flat != 0
            correct = (preds == target_flat) & mask
            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()
    
    return total_loss / len(dataloader), correct_tokens / total_tokens if total_tokens > 0 else 0


def main():
    set_seed(42)  # 固定随机种子
    
    config = load_config('config.yaml')
    
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    train_loader, val_loader = create_dataloaders(config)
    
    model = MyModel(
        input_channels=config['model']['audio_dim'],
        hidden_size=config['model']['hidden_size'],
        d_model=config['model']['d_model'],
        nhead=config['model']['num_heads'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        num_lstm_layers=config['model']['num_lstm_layers'],
        num_classes=config['model']['vocab_size'],
        dropout=config['model']['dropout'],
        sos_token_id=config['model']['sos_token_id'],
        eos_token_id=config['model']['eos_token_id'],
        max_decode_len=config['model']['max_decode_len']
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=config['model']['pad_token_id'])
    
    optimizer = AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # 余弦退火
    num_epochs = config['training']['num_epochs']
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    os.makedirs('checkpoints', exist_ok=True)
    writer = SummaryWriter('runs/audio_seq2seq')

    best_acc = 0
    grad_clip = config['training']['grad_clip']
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{num_epochs}")
        
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, grad_clip
        )
        print(f"Train Loss: {train_loss:.4f}, Train Token Acc: {train_acc:.4f}")
        
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}, Val Token Acc: {val_acc:.4f}")

        writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
        writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, 'checkpoints/best_model.pt')
            print(f"Saved best model with acc: {val_acc:.4f}")
        
        if epoch % config['training']['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, f'checkpoints/model_epoch_{epoch}.pt')
        
        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"Learning Rate: {current_lr:.6f}")

    writer.close()
    print(f"\nTraining complete! Best validation accuracy: {best_acc:.4f}")


if __name__ == '__main__':
    main()
