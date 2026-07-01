# Legacy Models

These files are archived from the original coursework directory for reference only. They are not imported by the package and should not be used as the official inference or training implementation.

- `model_53_reference.py`: closest original model reference; the packaged model is derived from this direction but fixes masking and packaging issues.
- `model_placeholder.py` and `model_placeholder_cn.py`: simplified model variants with placeholder zero-output inference.
- `model_54_random_inference.py`: experimental variant with random inference output and incompatible output layout for the current training code.

Use `src/speech_digit_recognition/model.py` for the maintained model.
