"""The adapter interface. The report code only ever sees TTSAdapter."""
from __future__ import annotations

import importlib
import io
import struct
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Audio:
    data: bytes          # a complete audio file, not raw samples
    ext: str = "wav"


class TTSAdapter(ABC):
    device = "cpu"  # where the model is loaded; adapters that can use a GPU set this

    def prepare(self, text: str) -> str:
        """Rewrite text into what this engine can actually read. Default: unchanged."""
        return text

    @abstractmethod
    def synthesize(self, text: str) -> Audio: ...


def build(name: str, **options) -> TTSAdapter:
    """Load tts_eval/models/<name>.py. Only the model in use gets imported."""
    return importlib.import_module(f".models.{name}", __package__).Adapter(**options)


def best_device() -> str:
    """The fastest device PyTorch can use here: NVIDIA GPU, Apple GPU, else CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps and mps.is_available() else "cpu"


def pcm_to_wav(samples, sample_rate: int) -> Audio:
    """Float samples in [-1, 1] -> 16-bit mono WAV."""
    pcm = b"".join(struct.pack("<h", int(max(-1.0, min(1.0, float(s))) * 32767))
                   for s in samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return Audio(buf.getvalue())
