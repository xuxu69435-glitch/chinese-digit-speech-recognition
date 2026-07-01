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

        # ===== 编码器 Encoder =====
        self.juanji = nn.Conv1d(
            input_channels,
            hidden_size,
            kernel_size=3,
            padding=1
        )

        self.shuang_lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.bianma_fc = nn.Linear(
            hidden_size * 2,
            d_model
        )

        # ===== 解码器 Decoder-only Transformer =====
        self.ci_embed = nn.Embedding(
            num_classes,
            d_model
        )

        jiema_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )

        self.jiemaqi = nn.TransformerDecoder(
            jiema_layer,
            num_layers=1
        )

        self.shuchu_fc = nn.Linear(
            d_model,
            num_classes
        )

    def forward(self, x, x_length, y, y_length):
        """
        x: [B, C, T]        输入音频特征
        x_length: [B]      音频真实长度
        y: [B, L]          文本输入
        y_length: [B]      文本长度
        """

        # ===== 编码器 =====
        x = F.relu(self.juanji(x))          # [B, H, T]
        x = x.transpose(1, 2)               # [B, T, H]

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            x_length.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, _ = self.shuang_lstm(packed)

        bianma_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True
        )                                   # [B, T, 2H]

        bianma_out = self.bianma_fc(
            bianma_out
        )                                   # [B, T, D]

        # ===== 解码器 =====
        mubiao = self.ci_embed(y)           # [B, L, D]

        L = y.size(1)
        yinguo_mask = torch.triu(
            torch.ones(L, L, device=y.device),
            diagonal=1
        ).bool()

        jiema_out = self.jiemaqi(
            mubiao,
            bianma_out,
            tgt_mask=yinguo_mask
        )                                   # [B, L, D]

        logits = self.shuchu_fc(
            jiema_out
        )                                   # [B, L, N]

        return logits

    def inference(self, x):
        """
        推理阶段（本作业中未使用）
        """
        B = x.size(0)
        return torch.zeros(
            B, 1,
            dtype=torch.long,
            device=x.device
        )