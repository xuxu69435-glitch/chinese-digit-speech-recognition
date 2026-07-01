from __future__ import annotations

import random
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .utils import (
    DIGIT_TO_TOKEN,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    SOS_TOKEN_ID,
    CHINESE_DIGITS,
    resolve_path,
)

warnings.filterwarnings("ignore", category=UserWarning, message="PySoundFile failed")
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")


class AudioProcessor:
    """Load audio, concatenate digit clips, and extract Mel spectrograms."""

    def __init__(self, config: dict[str, Any]):
        data_config = config["data"]
        self.sample_rate = int(data_config["sample_rate"])
        self.n_mels = int(data_config["n_mels"])
        self.n_fft = int(data_config["n_fft"])
        self.hop_length = int(data_config["hop_length"])
        self.concat_min = int(data_config.get("concat_min", 1))
        self.concat_max = int(data_config.get("concat_max", self.concat_min))
        self.silence_min = float(data_config.get("silence_min", 0.0))
        self.silence_max = float(data_config.get("silence_max", 0.0))

    def load_audio(self, audio_path: str | Path) -> np.ndarray:
        waveform, _ = librosa.load(str(audio_path), sr=self.sample_rate, mono=True)
        return waveform.astype(np.float32)

    def concatenate_audios(
        self,
        audio_paths: list[str | Path],
        rng: random.Random | None = None,
    ) -> np.ndarray:
        """Concatenate audio clips and insert random silence between them."""
        if not audio_paths:
            raise ValueError("audio_paths must not be empty")

        random_source = rng if rng is not None else random
        segments: list[np.ndarray] = []
        for index, audio_path in enumerate(audio_paths):
            segments.append(self.load_audio(audio_path))
            if index < len(audio_paths) - 1:
                duration = random_source.uniform(self.silence_min, self.silence_max)
                silence = np.zeros(int(duration * self.sample_rate), dtype=np.float32)
                segments.append(silence)
        return np.concatenate(segments)

    def extract_mel_spectrogram(self, waveform: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.T.astype(np.float32)

    def preprocess_paths(
        self,
        audio_paths: list[str | Path],
        rng: random.Random | None = None,
    ) -> np.ndarray:
        waveform = self.concatenate_audios(audio_paths, rng=rng)
        return self.extract_mel_spectrogram(waveform)

    def preprocess_file(self, audio_path: str | Path) -> np.ndarray:
        waveform = self.load_audio(audio_path)
        return self.extract_mel_spectrogram(waveform)


class ConcatenatedDigitDataset(Dataset):
    """Build digit sequences by randomly concatenating single-digit WAV files."""

    def __init__(
        self,
        data_dir: str | Path,
        config: dict[str, Any],
        split: str = "train",
        split_ratio: float | None = None,
    ):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        self.data_dir = Path(data_dir)
        self.config = config
        self.split = split
        self.audio_processor = AudioProcessor(config)
        self.seed = int(config.get("seed", config.get("data", {}).get("seed", 42)))

        data_config = config["data"]
        default_samples = 1000 if split == "train" else 200
        self.samples_per_epoch = int(
            data_config.get(f"{split}_samples_per_epoch", default_samples)
        )

        self.digit_groups = self._group_by_digit()
        if split_ratio is not None:
            self._apply_split(split_ratio)

        self.available_digits = sorted(
            digit for digit, files in self.digit_groups.items() if files
        )
        if not self.available_digits:
            raise ValueError(f"No labeled WAV files found in {self.data_dir}")

    @staticmethod
    def extract_digit_from_filename(filename: str) -> int | None:
        """Parse a digit label from common names such as 数字0_x.wav or sample_7.wav."""
        normalized = filename.lower()

        for pattern in (r"(?:数字|digit|num)[_\-\s]*([0-9])",):
            match = re.search(pattern, normalized)
            if match:
                return int(match.group(1))

        for digit, chinese in CHINESE_DIGITS.items():
            if chinese in filename:
                return digit

        for pattern in (
            r"(?:^|[_\-\s()+])([0-9])(?:$|[_\-\s()+])",
            r"([0-9])$",
        ):
            match = re.search(pattern, normalized)
            if match:
                return int(match.group(1))

        return None

    def _group_by_digit(self) -> dict[int, list[Path]]:
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {self.data_dir}")

        digit_groups: dict[int, list[Path]] = defaultdict(list)
        for audio_file in sorted(self.data_dir.glob("*.wav")) + sorted(
            self.data_dir.glob("*.WAV")
        ):
            digit = self.extract_digit_from_filename(audio_file.stem)
            if digit is not None:
                digit_groups[digit].append(audio_file)
        return digit_groups

    def _apply_split(self, train_ratio: float) -> None:
        rng = random.Random(self.seed)
        for digit in range(10):
            files = list(self.digit_groups.get(digit, []))
            rng.shuffle(files)
            split_index = int(len(files) * train_ratio)
            if self.split == "train":
                self.digit_groups[digit] = files[:split_index]
            else:
                self.digit_groups[digit] = files[split_index:]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_sequence(self, idx: int) -> tuple[list[int], list[Path], random.Random]:
        if self.split == "train":
            rng = random
        else:
            rng = random.Random(self.seed + idx)

        min_len = self.audio_processor.concat_min
        max_len = max(min_len, self.audio_processor.concat_max)
        sequence_len = rng.randint(min_len, max_len)

        digits = [rng.choice(self.available_digits) for _ in range(sequence_len)]
        paths = [rng.choice(self.digit_groups[digit]) for digit in digits]
        return digits, paths, rng

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        digits, audio_paths, rng = self._sample_sequence(idx)
        mel_spec = self.audio_processor.preprocess_paths(audio_paths, rng=rng)
        token_ids = [SOS_TOKEN_ID] + [DIGIT_TO_TOKEN[digit] for digit in digits] + [
            EOS_TOKEN_ID
        ]

        return {
            "mel_spec": torch.tensor(mel_spec, dtype=torch.float32),
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
        }


class DataCollator:
    """Pad variable-length Mel spectrograms and token sequences in a batch."""

    def __init__(self, max_seq_len: int = 2048, pad_token_id: int = PAD_TOKEN_ID):
        self.max_seq_len = int(max_seq_len)
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        mel_specs = [item["mel_spec"] for item in batch]
        max_audio_len = min(max(spec.shape[0] for spec in mel_specs), self.max_seq_len)

        padded_mel_specs: list[torch.Tensor] = []
        mel_lengths: list[int] = []
        for spec in mel_specs:
            spec = spec[:max_audio_len]
            mel_lengths.append(spec.shape[0])
            pad_len = max_audio_len - spec.shape[0]
            padded_mel_specs.append(F.pad(spec, (0, 0, 0, pad_len)))

        token_ids = [item["token_ids"] for item in batch]
        token_lengths = torch.tensor([tokens.numel() for tokens in token_ids], dtype=torch.long)
        max_token_len = max(tokens.numel() for tokens in token_ids)
        padded_tokens = [
            F.pad(tokens, (0, max_token_len - tokens.numel()), value=self.pad_token_id)
            for tokens in token_ids
        ]

        return {
            "mel_specs": torch.stack(padded_mel_specs),  # [B, T, F]
            "mel_spec_lengths": torch.tensor(mel_lengths, dtype=torch.long),
            "token_ids": torch.stack(padded_tokens),  # [B, L]
            "token_lengths": token_lengths,
        }


def create_dataloaders(
    config: dict[str, Any],
    config_dir: str | Path | None = None,
    batch_size: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    data_config = config["data"]
    training_config = config["training"]

    train_dir = resolve_path(data_config["train_data_path"], config_dir)
    val_dir = resolve_path(data_config["val_data_path"], config_dir)
    use_single_dir_split = train_dir.resolve() == val_dir.resolve()
    split_ratio = float(data_config.get("train_ratio", 0.9)) if use_single_dir_split else None

    train_dataset = ConcatenatedDigitDataset(
        train_dir,
        config,
        split="train",
        split_ratio=split_ratio,
    )
    val_dataset = ConcatenatedDigitDataset(
        val_dir,
        config,
        split="val",
        split_ratio=split_ratio,
    )

    collator = DataCollator(
        max_seq_len=config["model"]["max_seq_len"],
        pad_token_id=config["model"].get("pad_token_id", PAD_TOKEN_ID),
    )

    batch_size = batch_size or int(training_config["batch_size"])
    num_workers = int(training_config.get("num_workers", 0))
    pin_memory = bool(training_config.get("pin_memory", False)) and torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
