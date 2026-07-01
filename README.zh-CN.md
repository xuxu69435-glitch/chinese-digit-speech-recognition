# Chinese Digit Speech Recognition with PyTorch

这是一个基于 PyTorch 的中文数字语音序列识别项目，适合用于学习音频特征提取、Seq2Seq 建模、Transformer Decoder、训练验证流程和基础模型推理。

项目面向受限的中文数字序列识别任务：从单个数字的 WAV 音频中随机采样、拼接成数字序列，并训练模型预测对应 token 序列。它不是工业级通用 ASR 系统。

## 功能特性

- WAV 音频读取
- Mel Spectrogram 特征提取
- 随机数字音频拼接
- 静音间隔数据增强
- SOS / EOS / PAD token 序列标签
- Conv1D + BiLSTM + Transformer Decoder
- 变长序列 padding
- causal mask
- CrossEntropyLoss
- AdamW + CosineAnnealingLR
- gradient clipping
- TensorBoard logging
- checkpoint saving
- greedy decoding 推理入口

## 项目结构

```text
speech-digit-recognition/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── pyproject.toml
├── config.yaml
├── .gitignore
├── LICENSE
├── src/
│   └── speech_digit_recognition/
│       ├── __init__.py
│       ├── data.py
│       ├── model.py
│       ├── train.py
│       ├── infer.py
│       └── utils.py
├── scripts/
│   ├── train.ps1
│   └── infer.ps1
├── docs/
│   ├── MODEL_DESIGN.md
│   └── DATA_FORMAT.md
├── examples/
│   └── sample_config.yaml
├── experiments/
│   ├── legacy_code/
│   └── legacy_models/
└── tests/
    ├── test_data.py
    └── test_model_forward.py
```

## 安装

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Linux / macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 数据格式

真实数据不应提交到 GitHub。默认配置期望本地数据目录如下：

```text
data/
├── train/
│   ├── 数字0_001.wav
│   ├── 数字1_001.wav
│   └── ...
└── val/
    ├── 数字0_101.wav
    ├── 数字1_101.wav
    └── ...
```

文件名需要能解析出 0-9 的数字标签，例如 `数字0_001.wav`、`digit_7_003.wav`、`sample_5.wav`，也支持包含 `零` 到 `九` 的中文数字文件名。

更多说明见 [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)。

## 训练

准备数据并安装依赖后运行：

```bash
python -m speech_digit_recognition.train --config config.yaml
```

Windows PowerShell 也可以运行：

```powershell
.\scripts\train.ps1
```

checkpoint 默认保存到 `checkpoints/`，TensorBoard 日志默认保存到 `runs/`。这些目录已在 `.gitignore` 中忽略。

## 推理

训练得到 checkpoint 后，可以使用 greedy decoding：

```bash
python -m speech_digit_recognition.infer --config config.yaml --checkpoint checkpoints/best_model.pt --audio path/to/audio.wav
```

Windows PowerShell:

```powershell
.\scripts\infer.ps1 -Checkpoint checkpoints\best_model.pt -Audio path\to\audio.wav
```

当前推理只实现 greedy decoding，不包含 beam search、置信度估计或耗时 benchmark。

## 模型结构

```text
Mel Spectrogram -> Conv1D -> BiLSTM -> Linear Projection -> Transformer Decoder -> Token Prediction
```

Encoder 将变长 Mel 帧序列编码为音频上下文表示；Decoder 使用 shifted token 输入和 causal mask 做自回归 token 预测。

## 测试

最小测试不依赖真实 WAV 数据：

```bash
pytest
```

测试覆盖文件名数字解析、collator padding、模型 forward shape 和 CPU greedy decoding。

## Roadmap

- 增加 CER / WER 指标
- 支持真实连续语音识别
- 增加 beam search decoding
- 增加 ONNX 导出
- 增加推理耗时 benchmark
- 增加 GPU profiling
- 支持 API serving
