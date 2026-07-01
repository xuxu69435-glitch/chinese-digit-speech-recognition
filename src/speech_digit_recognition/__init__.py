"""Chinese digit speech recognition package."""

from .data import AudioProcessor, ConcatenatedDigitDataset, DataCollator
from .model import SpeechDigitRecognizer

__all__ = [
    "AudioProcessor",
    "ConcatenatedDigitDataset",
    "DataCollator",
    "SpeechDigitRecognizer",
]

__version__ = "0.1.0"
