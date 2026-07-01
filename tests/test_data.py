import torch

from speech_digit_recognition.data import ConcatenatedDigitDataset, DataCollator


def test_extract_digit_from_filename():
    cases = {
        "数字0_001": 0,
        "digit_7_abc": 7,
        "sample_5": 5,
        "九_002": 9,
    }
    for filename, expected in cases.items():
        assert ConcatenatedDigitDataset.extract_digit_from_filename(filename) == expected


def test_collator_pads_mel_and_tokens():
    collator = DataCollator(max_seq_len=8, pad_token_id=0)
    batch = [
        {
            "mel_spec": torch.ones(5, 80),
            "token_ids": torch.tensor([1, 3, 2], dtype=torch.long),
        },
        {
            "mel_spec": torch.ones(3, 80),
            "token_ids": torch.tensor([1, 4, 5, 2], dtype=torch.long),
        },
    ]

    output = collator(batch)

    assert output["mel_specs"].shape == (2, 5, 80)
    assert output["mel_spec_lengths"].tolist() == [5, 3]
    assert output["token_ids"].shape == (2, 4)
    assert output["token_lengths"].tolist() == [3, 4]
    assert output["token_ids"][0, -1].item() == 0
