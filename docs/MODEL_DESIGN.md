# Model Design

## Mel Spectrogram

Raw waveform samples are high dimensional and sensitive to phase and amplitude variation. Mel Spectrogram features compress the signal into short-time frequency energy bands that better match human auditory perception. For this digit task, Mel features provide a practical balance between information density and implementation simplicity.

## Conv1D Local Feature Extraction

The Conv1D stack runs over the time axis of Mel frames. It extracts local acoustic patterns such as short phonetic transitions and smooths frame-level noise before recurrent modeling. The convolution layers keep the sequence length unchanged, so downstream masks and lengths remain easy to track.

## BiLSTM Temporal Context

Digit pronunciation depends on temporal context. A bidirectional LSTM reads the frame sequence in both directions and produces contextual states for each time step. This is useful for a constrained offline recognition task where the full utterance is available during training and inference.

## Transformer Decoder Token Prediction

The Transformer Decoder receives shifted target tokens during training. It uses masked self-attention over previous tokens and cross-attention over the encoded audio states. The output projection predicts the next token at every decoder step.

## SOS / EOS / PAD Tokens

- `SOS` marks the beginning of a sequence and is the first decoder input.
- `EOS` marks the end of the predicted digit sequence.
- `PAD` fills shorter sequences inside a batch and is ignored by the loss.

Digit tokens use ids `3-12`, corresponding to digits `0-9`.

## Causal Mask

The decoder causal mask prevents a token position from attending to future target tokens. This keeps training aligned with autoregressive inference, where the model only knows tokens it has already generated.

## Current Limitations

- The task assumes filenames provide digit labels.
- Training data is synthesized by concatenating isolated digit clips.
- Greedy decoding is implemented, but beam search is not.
- Token Accuracy is available, but CER / WER are not yet implemented.
- The model is intended for a constrained digit sequence task, not open-vocabulary ASR.
