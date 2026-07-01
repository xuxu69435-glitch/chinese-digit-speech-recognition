import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class AudioEncoder(nn.Module):
    def __init__(self, input_channels, hidden_size, d_model, nhead, num_lstm_layers, dropout=0.1):
        super(AudioEncoder, self).__init__()
        self.d_model = d_model
        
        # 卷积层用于降维和特征提取
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_channels, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # BiLSTM层
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, 
            num_lstm_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0
        )
        
        # 线性投影到d_model维度
        self.projection = nn.Linear(hidden_size * 2, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, lengths):
        # x: [B, F, T]
        # 卷积处理
        x = self.conv_layers(x)  # [B, hidden_size, T]
        x = x.transpose(1, 2)    # [B, T, hidden_size]
        
        # LSTM处理
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, (hidden, cell) = self.lstm(packed_x)
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )  # [B, T, hidden_size*2]
        
        # 投影到d_model维度
        x = self.projection(lstm_output)  # [B, T, d_model]
        x = x * math.sqrt(self.d_model)
        
        # 位置编码
        x = self.pos_encoding(x.transpose(0, 1)).transpose(0, 1)  # [B, T, d_model]
        
        # Transformer编码器
        # 创建注意力mask
        max_len = x.size(1)
        mask = torch.arange(max_len).expand(len(lengths), max_len) < lengths.unsqueeze(1)
        mask = mask.to(x.device)
        
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        x = self.dropout(x)
        
        return x  # [B, T, d_model]

class TextDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, max_decode_len, dropout=0.1):
        super(TextDecoder, self).__init__()
        self.d_model = d_model
        self.max_decode_len = max_decode_len
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 输出层
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tgt, memory, tgt_mask=None, memory_key_padding_mask=None):
        # tgt: [B, L]
        # memory: [B, T, d_model]
        
        # 词嵌入
        x = self.embedding(tgt)  # [B, L, d_model]
        x = x * math.sqrt(self.d_model)
        
        # 位置编码
        x = self.pos_encoding(x.transpose(0, 1)).transpose(0, 1)  # [B, L, d_model]
        x = self.dropout(x)
        
        # Transformer解码器
        output = self.transformer_decoder(
            x, memory, 
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )  # [B, L, d_model]
        
        # 输出投影
        logits = self.output_proj(output)  # [B, L, vocab_size]
        
        return logits

class MyModel(nn.Module):
    def __init__(self, input_channels, hidden_size, d_model, nhead, num_decoder_layers, 
                 num_lstm_layers, num_classes, dropout, sos_token_id, eos_token_id, 
                 max_decode_len):
        super(MyModel, self).__init__()
        
        self.sos_token_id = sos_token_id
        self.eos_token_id = eos_token_id
        self.max_decode_len = max_decode_len
        self.num_classes = num_classes
        
        # 编码器
        self.encoder = AudioEncoder(
            input_channels=input_channels,
            hidden_size=hidden_size,
            d_model=d_model,
            nhead=nhead,
            num_lstm_layers=num_lstm_layers,
            dropout=dropout
        )
        
        # 解码器
        self.decoder = TextDecoder(
            vocab_size=num_classes,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            max_decode_len=max_decode_len,
            dropout=dropout
        )
        
        # 初始化参数
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def forward(self, mel_specs, mel_lengths, y_input, y_len):
        # mel_specs: [B, F, T]
        # y_input: [B, L-1]  (去掉了最后一个token)
        
        # 编码器前向传播
        memory = self.encoder(mel_specs, mel_lengths)  # [B, T, d_model]
        
        # 创建memory的padding mask
        max_mel_len = memory.size(1)
        memory_mask = torch.arange(max_mel_len).expand(len(mel_lengths), max_mel_len) >= mel_lengths.unsqueeze(1)
        memory_mask = memory_mask.to(memory.device)
        
        # 创建目标序列的causal mask
        tgt_len = y_input.size(1)
        tgt_mask = self._generate_square_subsequent_mask(tgt_len).to(y_input.device)
        
        # 解码器前向传播
        logits = self.decoder(
            y_input, memory, 
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_mask
        )  # [B, L-1, vocab_size]
        
        return logits
    
    def inference(self, mel_spec, mel_length):
        # 单样本推理
        self.eval()
        
        with torch.no_grad():
            # 编码器前向传播
            memory = self.encoder(mel_spec.unsqueeze(0), mel_length.unsqueeze(0))  # [1, T, d_model]
            
            # 初始化解码序列
            decoder_input = torch.tensor([[self.sos_token_id]], device=mel_spec.device)  # [1, 1]
            decoded_tokens = []
            
            for i in range(self.max_decode_len):
                # 解码器前向传播
                logits = self.decoder(decoder_input, memory)  # [1, current_len, vocab_size]
                
                # 获取最后一个时间步的预测
                next_token_logits = logits[0, -1, :]  # [vocab_size]
                next_token = torch.argmax(next_token_logits, dim=-1)
                
                # 如果遇到EOS token则停止
                if next_token.item() == self.eos_token_id:
                    break
                
                decoded_tokens.append(next_token.item())
                
                # 更新解码器输入
                decoder_input = torch.cat([
                    decoder_input, 
                    next_token.unsqueeze(0).unsqueeze(0)
                ], dim=1)
            
            return decoded_tokens