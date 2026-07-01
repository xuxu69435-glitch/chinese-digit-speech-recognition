from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import AudioProcessor
from .model import build_model
from .utils import get_device, load_config, tokens_to_digit_string


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run greedy decoding on a WAV file.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--audio", required=True, help="Path to a WAV audio file.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--max-decode-len", type=int, default=None)
    return parser.parse_args()


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = get_device(args.device or config["training"].get("device", "auto"))

    model = build_model(config).to(device)
    load_checkpoint(model, Path(args.checkpoint), device)
    model.eval()

    processor = AudioProcessor(config)
    mel_spec = processor.preprocess_file(args.audio)
    mel_tensor = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)
    mel_lengths = torch.tensor([mel_spec.shape[0]], dtype=torch.long)

    mel_tensor = mel_tensor.to(device)
    mel_lengths = mel_lengths.to(device)
    tokens = model.greedy_decode(
        mel_tensor,
        mel_lengths,
        max_decode_len=args.max_decode_len,
    ).squeeze(0)
    token_list = tokens.cpu().tolist()

    print(f"Predicted tokens: {token_list}")
    print(f"Predicted digits: {tokens_to_digit_string(token_list)}")


if __name__ == "__main__":
    main()
