# Chinese Digit Speech Recognition with PyTorch

A compact PyTorch project for Chinese digit speech sequence recognition. It is designed for learning audio feature extraction, sequence-to-sequence modeling, Transformer decoder training, validation, and basic greedy inference.

This is not a production ASR system. The project focuses on a constrained digit sequence task where short WAV clips of single Chinese digits are randomly concatenated into training sequences.

## Features

- WAV audio loading
- Mel Spectrogram feature extraction
- Random digit audio concatenation
- Random silence interval augmentation
- SOS / EOS / PAD token sequence labels
- Conv1D + BiLSTM + Transformer Decoder
- Variable-length sequence padding
- Causal mask for autoregressive decoding
- CrossEntropyLoss with PAD ignored
- AdamW + CosineAnnealingLR
- Gradient clipping
- TensorBoard logging
- Checkpoint saving
- Greedy decoding inference entry point

## Project Structure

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

## Installation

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

## Data Format

Place local WAV data outside version control. The default config expects:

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

The filename must contain a parseable digit label from 0 to 9. Supported examples include `数字0_001.wav`, `digit_7_003.wav`, `sample_5.wav`, and names containing Chinese numerals such as `零_001.wav`.

See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) for details.

## Training

After installing the package and preparing data:

```bash
python -m speech_digit_recognition.train --config config.yaml
```

On Windows PowerShell you can also run:

```powershell
.\scripts\train.ps1
```

Checkpoints are saved under `checkpoints/` and TensorBoard logs under `runs/`. Both directories are ignored by Git.

## Inference

Greedy decoding is available for a trained checkpoint:

```bash
python -m speech_digit_recognition.infer --config config.yaml --checkpoint checkpoints/best_model.pt --audio path/to/audio.wav
```

Windows PowerShell:

```powershell
.\scripts\infer.ps1 -Checkpoint checkpoints\best_model.pt -Audio path\to\audio.wav
```

Current inference uses greedy decoding only. Beam search, confidence scores, and runtime benchmarking are left for future work.

## Model Architecture

```text
Mel Spectrogram -> Conv1D -> BiLSTM -> Linear Projection -> Transformer Decoder -> Token Prediction
```

The encoder converts variable-length Mel frames into contextual audio states. The decoder consumes shifted token inputs with a causal mask and predicts the next token at each position.

## Tests

The tests do not require real WAV data:

```bash
pytest
```

They cover filename digit parsing, batch padding, model forward shape, and CPU greedy decoding.

## Roadmap

- Add CER / WER metrics
- Support real continuous speech recognition data
- Add beam search decoding
- Add ONNX export
- Add inference latency benchmark
- Add GPU profiling
- Support API serving
