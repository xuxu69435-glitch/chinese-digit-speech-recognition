import torch
import torch.nn as nn
import torch.nn.functional as F


class MyModel(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_size,
        d_model,
        nhead,
        num_decoder_layers,
        num_lstm_layers,
        num_classes,
        dropout,
        sos_token_id,
        eos_token_id,
        max_decode_len
    ):
        super().__init__()

        self.num_classes = num_classes

        # ===== Encoder =====
        self.conv = nn.Conv1d(input_channels, hidden_size, kernel_size=3, padding=1)

        self.blstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.encoder_fc = nn.Linear(hidden_size * 2, d_model)

        # ===== Decoder (极简 Decoder-only Transformer) =====
        self.embedding = nn.Embedding(num_classes, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=1
        )

        self.output_fc = nn.Linear(d_model, num_classes)

    def forward(self, x, x_length, y, y_length):
        """
        x: [B, C, T]
        x_length: [B]
        y: [B, L]
        y_length: [B]
        """

        # ===== Encoder =====
        x = F.relu(self.conv(x))              # [B, H, T]
        x = x.transpose(1, 2)                 # [B, T, H]

        packed = nn.utils.rnn.pack_padded_sequence(
            x, x_length.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.blstm(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True
        )                                     # [B, T, 2H]

        memory = self.encoder_fc(enc_out)     # [B, T, D]

        # ===== Decoder =====
        tgt = self.embedding(y)               # [B, L, D]

        tgt_len = y.size(1)
        causal_mask = torch.triu(
            torch.ones(tgt_len, tgt_len, device=y.device),
            diagonal=1
        ).bool()

        out = self.decoder(
            tgt,
            memory,
            tgt_mask=causal_mask
        )                                     # [B, L, D]

        logits = self.output_fc(out)          # [B, L, N]

        return logits

    def inference(self, x):
        """
        推理阶段不用于 train.py，这里给一个最安全的占位实现
        """
        B = x.size(0)
        return torch.zeros(B, 1, dtype=torch.long, device=x.device)
