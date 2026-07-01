from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .utils import EOS_TOKEN_ID, PAD_TOKEN_ID, SOS_TOKEN_ID


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for batch-first tensors."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds positional encoding size")
        return x + self.pe[:, : x.size(1)]


class AudioEncoder(nn.Module):
    """Conv1D + BiLSTM encoder over Mel spectrogram frames."""

    def __init__(
        self,
        input_channels: int,
        hidden_size: int,
        d_model: int,
        num_lstm_layers: int,
        dropout: float = 0.1,
        max_seq_len: int = 5000,
    ):
        super().__init__()
        self.d_model = d_model
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_channels, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.projection = nn.Linear(hidden_size * 2, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_seq_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mel_specs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # mel_specs: [B, F, T]
        conv_out = self.conv_layers(mel_specs).transpose(1, 2)  # [B, T, H]
        lengths = lengths.clamp(min=1, max=conv_out.size(1))

        packed = nn.utils.rnn.pack_padded_sequence(
            conv_out,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=conv_out.size(1),
        )

        memory = self.projection(lstm_out) * math.sqrt(self.d_model)
        memory = self.positional_encoding(memory)
        return self.dropout(memory)


class TextDecoder(nn.Module):
    """Transformer decoder that predicts digit tokens autoregressively."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        d_ff: int,
        dropout: float = 0.1,
        max_decode_len: int = 100,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_decode_len + 2)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        target_tokens: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = self.embedding(target_tokens) * math.sqrt(self.d_model)
        target = self.dropout(self.positional_encoding(target))
        decoded = self.decoder(
            target,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_projection(decoded)


class SpeechDigitRecognizer(nn.Module):
    """Seq2Seq model for Chinese digit speech sequence recognition."""

    def __init__(
        self,
        input_channels: int,
        hidden_size: int,
        d_model: int,
        nhead: int,
        num_decoder_layers: int,
        num_lstm_layers: int,
        num_classes: int,
        dropout: float,
        sos_token_id: int = SOS_TOKEN_ID,
        eos_token_id: int = EOS_TOKEN_ID,
        pad_token_id: int = PAD_TOKEN_ID,
        max_decode_len: int = 100,
        max_seq_len: int = 5000,
        d_ff: int | None = None,
    ):
        super().__init__()
        self.sos_token_id = int(sos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.max_decode_len = int(max_decode_len)
        self.num_classes = int(num_classes)

        self.encoder = AudioEncoder(
            input_channels=input_channels,
            hidden_size=hidden_size,
            d_model=d_model,
            num_lstm_layers=num_lstm_layers,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        self.decoder = TextDecoder(
            vocab_size=num_classes,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            d_ff=d_ff or d_model * 4,
            dropout=dropout,
            max_decode_len=max_decode_len,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def generate_causal_mask(size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(size, size, dtype=torch.bool, device=device),
            diagonal=1,
        )

    @staticmethod
    def make_padding_mask(
        lengths: torch.Tensor,
        max_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        positions = torch.arange(max_len, device=device).unsqueeze(0)
        return positions >= lengths.to(device).unsqueeze(1)

    def forward(
        self,
        mel_specs: torch.Tensor,
        mel_lengths: torch.Tensor,
        y_input: torch.Tensor,
        y_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # mel_specs: [B, F, T], y_input: [B, L]
        memory = self.encoder(mel_specs, mel_lengths)
        memory_padding_mask = self.make_padding_mask(
            mel_lengths.clamp(max=memory.size(1)),
            memory.size(1),
            memory.device,
        )
        tgt_mask = self.generate_causal_mask(y_input.size(1), y_input.device)
        tgt_padding_mask = y_input.eq(self.pad_token_id)

        return self.decoder(
            y_input,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )

    @torch.no_grad()
    def greedy_decode(
        self,
        mel_specs: torch.Tensor,
        mel_lengths: torch.Tensor,
        max_decode_len: int | None = None,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding for a batch of Mel spectrograms."""
        max_len = max_decode_len or self.max_decode_len
        batch_size = mel_specs.size(0)
        generated = torch.full(
            (batch_size, 1),
            self.sos_token_id,
            dtype=torch.long,
            device=mel_specs.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=mel_specs.device)

        for _ in range(max_len):
            logits = self.forward(mel_specs, mel_lengths, generated)
            next_tokens = logits[:, -1].argmax(dim=-1)
            next_tokens = next_tokens.masked_fill(finished, self.pad_token_id)
            generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
            finished = finished | next_tokens.eq(self.eos_token_id)
            if bool(finished.all()):
                break

        return generated[:, 1:]

    def inference(self, mel_spec: torch.Tensor, mel_length: torch.Tensor) -> list[int]:
        """Compatibility wrapper for single-sample greedy decoding."""
        if mel_spec.dim() == 2:
            mel_spec = mel_spec.unsqueeze(0)
        if mel_length.dim() == 0:
            mel_length = mel_length.unsqueeze(0)
        return self.greedy_decode(mel_spec, mel_length).squeeze(0).tolist()


def build_model(config: dict[str, Any]) -> SpeechDigitRecognizer:
    model_config = config["model"]
    data_config = config.get("data", {})
    return SpeechDigitRecognizer(
        input_channels=int(model_config.get("audio_dim", data_config.get("n_mels", 80))),
        hidden_size=int(model_config["hidden_size"]),
        d_model=int(model_config["d_model"]),
        nhead=int(model_config["num_heads"]),
        num_decoder_layers=int(model_config["num_decoder_layers"]),
        num_lstm_layers=int(model_config["num_lstm_layers"]),
        num_classes=int(model_config["vocab_size"]),
        dropout=float(model_config.get("dropout", 0.1)),
        sos_token_id=int(model_config.get("sos_token_id", SOS_TOKEN_ID)),
        eos_token_id=int(model_config.get("eos_token_id", EOS_TOKEN_ID)),
        pad_token_id=int(model_config.get("pad_token_id", PAD_TOKEN_ID)),
        max_decode_len=int(model_config.get("max_decode_len", 100)),
        max_seq_len=int(model_config.get("max_seq_len", 5000)),
        d_ff=int(model_config.get("d_ff", model_config["d_model"] * 4)),
    )


MyModel = SpeechDigitRecognizer
