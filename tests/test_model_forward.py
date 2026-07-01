import torch

from speech_digit_recognition.model import build_model


def _small_config():
    return {
        "data": {"n_mels": 80},
        "model": {
            "d_model": 32,
            "num_heads": 4,
            "d_ff": 64,
            "num_decoder_layers": 1,
            "hidden_size": 16,
            "num_lstm_layers": 1,
            "audio_dim": 80,
            "vocab_size": 13,
            "max_seq_len": 128,
            "max_decode_len": 8,
            "pad_token_id": 0,
            "sos_token_id": 1,
            "eos_token_id": 2,
            "dropout": 0.0,
        },
    }


def test_model_forward_shape_on_cpu():
    model = build_model(_small_config())
    model.eval()

    mel_specs = torch.randn(2, 80, 24)
    mel_lengths = torch.tensor([24, 20], dtype=torch.long)
    y_input = torch.tensor(
        [
            [1, 3, 4, 5],
            [1, 8, 2, 0],
        ],
        dtype=torch.long,
    )
    y_lengths = torch.tensor([4, 3], dtype=torch.long)

    with torch.no_grad():
        logits = model(mel_specs, mel_lengths, y_input, y_lengths)

    assert logits.shape == (2, 4, 13)


def test_greedy_decode_runs_on_cpu():
    model = build_model(_small_config())
    model.eval()

    mel_specs = torch.randn(2, 80, 24)
    mel_lengths = torch.tensor([24, 20], dtype=torch.long)

    decoded = model.greedy_decode(mel_specs, mel_lengths, max_decode_len=4)

    assert decoded.shape[0] == 2
    assert decoded.shape[1] <= 4
