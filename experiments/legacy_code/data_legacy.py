import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='PySoundFile failed')
warnings.filterwarnings('ignore', category=FutureWarning, module='librosa')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
import os
from pathlib import Path
from collections import defaultdict
import random
from typing import List, Tuple, Dict


class AudioProcessor:
    def __init__(self, config):
        self.sample_rate = config['data']['sample_rate']
        self.n_mels = config['data']['n_mels']
        self.n_fft = config['data']['n_fft']
        self.hop_length = config['data']['hop_length']
        
        self.concat_min = config['data']['concat_min']
        self.concat_max = config['data']['concat_max']
        self.silence_min = config['data']['silence_min']
        self.silence_max = config['data']['silence_max']
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """加载音频文件"""
        waveform, sr = librosa.load(audio_path, sr=self.sample_rate)
        return waveform
    
    def concatenate_audios(self, audio_paths: List[str]) -> np.ndarray:
        waveforms = []
        
        for audio_path in audio_paths:
            waveform = self.load_audio(audio_path)
            waveforms.append(waveform)
        
        # 在拼接处添加随机长度的静音
        concatenated = []
        for i, waveform in enumerate(waveforms):
            concatenated.append(waveform)
            
            # 不在最后一个音频后添加静音
            if i < len(waveforms) - 1:
                silence_duration = np.random.uniform(self.silence_min, self.silence_max)
                silence_samples = int(silence_duration * self.sample_rate)
                silence = np.zeros(silence_samples)
                concatenated.append(silence)
        
        return np.concatenate(concatenated)
    
    def extract_mel_spectrogram(self, waveform: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.T  # (time_steps, n_mels)
    

    
    def preprocess(self, audio_paths: List[str]) -> np.ndarray:
        waveform = self.concatenate_audios(audio_paths)
        
        mel_spec = self.extract_mel_spectrogram(waveform)
        
        return mel_spec

PAD_TOKEN = 0
SOS_TOKEN = 1
EOS_TOKEN = 2

DIGIT_TOKENS = {
    0: [SOS_TOKEN, 3, EOS_TOKEN],  # 零
    1: [SOS_TOKEN, 4, EOS_TOKEN],  # 一
    2: [SOS_TOKEN, 5, EOS_TOKEN],  # 二
    3: [SOS_TOKEN, 6, EOS_TOKEN],  # 三
    4: [SOS_TOKEN, 7, EOS_TOKEN],  # 四
    5: [SOS_TOKEN, 8, EOS_TOKEN],  # 五
    6: [SOS_TOKEN, 9, EOS_TOKEN],  # 六
    7: [SOS_TOKEN, 10, EOS_TOKEN], # 七
    8: [SOS_TOKEN, 11, EOS_TOKEN], # 八
    9: [SOS_TOKEN, 12, EOS_TOKEN], # 九
}

class ConcatenatedAudioDataset(Dataset):
    def __init__(self, data_dir: str, config: dict, split: str = 'train'):
        self.data_dir = Path(data_dir)
        self.config = config
        self.split = split
        self.audio_processor = AudioProcessor(config)
        
        # 按数字分组
        self.digit_groups = self._group_by_digit()
        
        # 划分数据集
        self._split_dataset()
        
        self.samples = self._generate_samples()
    
    def _group_by_digit(self) -> Dict[int, List[str]]:
        digit_groups = defaultdict(list)
        
        if not self.data_dir.exists():
            raise ValueError(f"数据目录不存在: {self.data_dir}")
        
        for audio_file in self.data_dir.glob('*.wav'):
            filename = audio_file.stem 
            digit = self._extract_digit_from_filename(filename)
            
            if digit is not None:
                digit_groups[digit].append(str(audio_file))
        
        return digit_groups
    
    def _extract_digit_from_filename(self, filename: str) -> int:
        import re
        
        match = re.search(r'数字(\d)', filename)
        if match:
            digit = int(match.group(1))
            if 0 <= digit <= 9:
                return digit
        
        match = re.search(r'\((\d)\)', filename)
        if match:
            digit = int(match.group(1))
            if 0 <= digit <= 9:
                return digit
        
        for sep in ['_', '+', '-']:
            parts = filename.split(sep)
            if len(parts) > 0:
                last_part = parts[-1]
                try:
                    digit = int(last_part)
                    if 0 <= digit <= 9:
                        return digit
                except ValueError:
                    continue
        
        match = re.search(r'(\d)$', filename)
        if match:
            digit = int(match.group(1))
            if 0 <= digit <= 9:
                return digit
        
        return None
    
    def _split_dataset(self):
        train_ratio = self.config['data']['train_ratio']
        
        for digit in range(10):
            audio_files = self.digit_groups[digit]
            random.shuffle(audio_files)
            
            split_idx = int(len(audio_files) * train_ratio)
            
            if self.split == 'train':
                self.digit_groups[digit] = audio_files[:split_idx]
            else:  # val
                self.digit_groups[digit] = audio_files[split_idx:]
    
    def _generate_samples(self) -> List[Tuple[int, int]]:
        samples = []
        for digit in range(10):
            num_audios = len(self.digit_groups[digit])
            if num_audios >= self.audio_processor.concat_min:
                for sample_id in range(num_audios):
                    samples.append((digit, sample_id))
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        digit, sample_id = self.samples[idx]
        available_audios = self.digit_groups[digit]
        
        if self.split == 'train':
            # 训练集：随机拼接
            num_concat = random.randint(
                self.audio_processor.concat_min,
                min(self.audio_processor.concat_max, len(available_audios))
            )
            selected_audios = random.sample(available_audios, num_concat)
        else:
            # 验证集：固定拼接
            rng = random.Random(idx)
            num_concat = rng.randint(
                self.audio_processor.concat_min,
                min(self.audio_processor.concat_max, len(available_audios))
            )
            selected_audios = rng.sample(available_audios, num_concat)
        
        mel_spec = self.audio_processor.preprocess(selected_audios)
        
        digit_token = 3 + digit  # 数字 0-9 对应 Token 3-12
        token_ids = [SOS_TOKEN] + [digit_token] * num_concat + [EOS_TOKEN]
        
        return {
            'mel_spec': torch.FloatTensor(mel_spec),
            'token_ids': torch.LongTensor(token_ids),
        }


class DataCollator:
    def __init__(self, max_seq_len: int = 2048):
        self.max_seq_len = max_seq_len
    
    def __call__(self, batch: List[Dict]) -> Dict:
        # Padding
        mel_specs = [item['mel_spec'] for item in batch]
        
        max_audio_len = min(max(spec.shape[0] for spec in mel_specs), self.max_seq_len)
        padded_mel_specs = []
        actual_lengths = []  # 记录实际长度
        
        for spec in mel_specs:
            seq_len = spec.shape[0]
            if seq_len > max_audio_len:
                spec = spec[:max_audio_len]
                seq_len = max_audio_len  # 截断后更新长度
            
            actual_lengths.append(seq_len)
            
            pad_len = max_audio_len - seq_len
            padded_spec = F.pad(spec, (0, 0, 0, pad_len))
            padded_mel_specs.append(padded_spec)
        
        mel_specs_tensor = torch.stack(padded_mel_specs)
        mel_spec_lengths = torch.tensor(actual_lengths, dtype=torch.long)  # 使用实际长度
        
        # token padding
        token_ids_list = [item['token_ids'] for item in batch]
        token_lengths = torch.tensor([len(t) for t in token_ids_list])
        max_text_len = max(len(t) for t in token_ids_list)
        
        padded_token_ids = []
        for tokens in token_ids_list:
            pad_len = max_text_len - len(tokens)
            padded_tokens = F.pad(tokens, (0, pad_len), value=PAD_TOKEN)
            padded_token_ids.append(padded_tokens)
            
        token_ids_tensor = torch.stack(padded_token_ids)
        
        return {
            'mel_specs': mel_specs_tensor,            # [B, T, F]
            'mel_spec_lengths': mel_spec_lengths,     # [B]
            'token_ids': token_ids_tensor,            # [B, L]
            'token_lengths': token_lengths,           # [B]
        }



def create_dataloaders(config: dict, batch_size: int = None) -> Tuple[DataLoader, DataLoader]:
    if batch_size is None:
        batch_size = config['training']['batch_size']
    train_dataset = ConcatenatedAudioDataset(
        config['data']['train_data_path'],
        config,
        split='train'
    )
    
    val_dataset = ConcatenatedAudioDataset(
        config['data']['val_data_path'],
        config,
        split='val'
    )
    
    print(f"\n数据集大小:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    
    # 创建 collator
    collator = DataCollator(max_seq_len=config['model']['max_seq_len'])
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory']
    )
    
    return train_loader, val_loader
