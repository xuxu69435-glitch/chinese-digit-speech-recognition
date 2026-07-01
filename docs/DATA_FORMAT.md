# Data Format

## Directory Layout

The default configuration uses separate training and validation directories:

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

If `train_data_path` and `val_data_path` point to the same directory, the loader applies `train_ratio` to split files per digit.

## WAV Naming Rules

Each WAV filename must contain a parseable digit label from `0` to `9`.

Supported examples:

- `数字0_001.wav`
- `digit_7_003.wav`
- `num-4-a.wav`
- `sample_5.wav`
- `零_001.wav`
- `九_002.wav`

Files without a parseable digit label are skipped.

## Label Parsing

The dataset first checks explicit numeric patterns such as `数字0`, `digit_7`, and separator-delimited digits. It also supports Chinese numerals from `零` to `九`. Parsed digits are mapped to token ids:

```text
PAD: 0
SOS: 1
EOS: 2
digit 0-9: 3-12
```

For example, a sampled digit sequence `[3, 8, 1]` becomes:

```text
[SOS, digit_3, digit_8, digit_1, EOS]
```

## Train / Validation Split

The recommended setup is to prepare separate `data/train` and `data/val` folders. When only one folder is available, set both paths to the same directory and control the split with `data.train_ratio`.

## Random Concatenation And Silence Augmentation

At each dataset step, the loader samples a random sequence length between `concat_min` and `concat_max`, selects single-digit WAV files, inserts random silence between adjacent clips, and extracts one Mel Spectrogram from the concatenated waveform.

Validation sampling is deterministic for a given index and seed. Training sampling is random, so each epoch can see different digit sequences.

## GitHub Data Policy

Do not upload raw datasets, large audio files, generated Mel caches, TensorBoard logs, or checkpoints to GitHub. The repository `.gitignore` excludes `data/`, `*.wav`, `checkpoints/`, `runs/`, and common model artifact extensions.
