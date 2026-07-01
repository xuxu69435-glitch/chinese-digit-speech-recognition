from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

PAD_TOKEN_ID = 0
SOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
DIGIT_TOKEN_OFFSET = 3

DIGIT_TO_TOKEN = {digit: digit + DIGIT_TOKEN_OFFSET for digit in range(10)}
TOKEN_TO_DIGIT = {token: digit for digit, token in DIGIT_TO_TOKEN.items()}
CHINESE_DIGITS = {
    0: "零",
    1: "一",
    2: "二",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a config path relative to the config file directory."""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute() and base_dir is not None:
        resolved = Path(base_dir) / resolved
    return resolved


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_name: str = "auto") -> torch.device:
    """Return a CUDA device when requested and available; otherwise CPU."""
    normalized = device_name.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def tokens_to_digits(tokens: Iterable[int], stop_at_eos: bool = True) -> list[int]:
    """Convert token ids back to digit ids, skipping special tokens."""
    digits: list[int] = []
    for token in tokens:
        token_id = int(token)
        if token_id == EOS_TOKEN_ID and stop_at_eos:
            break
        if token_id in (PAD_TOKEN_ID, SOS_TOKEN_ID, EOS_TOKEN_ID):
            continue
        if token_id in TOKEN_TO_DIGIT:
            digits.append(TOKEN_TO_DIGIT[token_id])
    return digits


def tokens_to_digit_string(tokens: Iterable[int]) -> str:
    """Convert token ids to a compact digit string such as '1039'."""
    return "".join(str(digit) for digit in tokens_to_digits(tokens))
