"""TTS adapters. The report code only ever sees TTSAdapter.synthesize()."""
from __future__ import annotations

import io
import math
import os
import struct
import subprocess
import tempfile
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Audio:
    data: bytes          # a complete audio file, not raw samples
    ext: str = "wav"     # wav, mp3, ogg ...


class TTSAdapter(ABC):
    """The one interface the rest of the program depends on."""

    def prepare(self, text: str) -> str:
        """Rewrite text into what this engine can actually read. Default: unchanged."""
        return text

    @abstractmethod
    def synthesize(self, text: str) -> Audio: ...


REGISTRY: dict[str, type[TTSAdapter]] = {}


def register(kind: str):
    def wrap(cls):
        REGISTRY[kind] = cls
        return cls
    return wrap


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


@register("mock")
class MockTTS(TTSAdapter):
    """A beep whose length follows the text. Tests the pipeline, not speech."""

    def __init__(self, sample_rate: int = 16000):
        self.sr = sample_rate

    def synthesize(self, text):
        n = int(self.sr * min(0.03 * len(text), 3.0))
        return pcm_to_wav((0.2 * math.sin(2 * math.pi * 440 * i / self.sr)
                           for i in range(n)), self.sr)


@register("command")
class CommandTTS(TTSAdapter):
    """Any CLI engine. Placeholders: {text}, {text_file}, {out}."""

    def __init__(self, command: list[str], ext: str = "wav", timeout: float = 120):
        self.command, self.ext, self.timeout = command, ext, timeout

    def synthesize(self, text):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d, "in.txt"), Path(d, f"out.{self.ext}")
            src.write_text(text, encoding="utf-8")
            values = {"{text}": text, "{text_file}": str(src), "{out}": str(out)}
            args = []
            for arg in self.command:
                for key, val in values.items():
                    if key in arg:
                        arg = arg.replace(key, val)
                        break
                args.append(arg)
            subprocess.run(args, check=True, capture_output=True, timeout=self.timeout)
            return Audio(out.read_bytes(), self.ext)


@register("http")
class HTTPTTS(TTSAdapter):
    """Any REST engine that answers a JSON POST with audio bytes.
    "{text}" in the body is replaced; $VARS in headers come from the environment."""

    def __init__(self, url: str, body: dict, headers: dict | None = None,
                 ext: str = "mp3", timeout: float = 60):
        self.url, self.body, self.headers = url, body, headers or {}
        self.ext, self.timeout = ext, timeout

    def _fill(self, node, text):
        if isinstance(node, dict):
            return {k: self._fill(v, text) for k, v in node.items()}
        if isinstance(node, list):
            return [self._fill(v, text) for v in node]
        return node.replace("{text}", text) if isinstance(node, str) else node

    def synthesize(self, text):
        import requests
        r = requests.post(
            self.url, json=self._fill(self.body, text), timeout=self.timeout,
            headers={k: os.path.expandvars(v) for k, v in self.headers.items()})
        r.raise_for_status()
        return Audio(r.content, self.ext)


@register("hf_vits")
class HFVitsTTS(TTSAdapter):
    """Local Hugging Face VITS model (needs torch and transformers)."""

    def __init__(self, model_id: str = "facebook/mms-tts-ara"):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = VitsModel.from_pretrained(model_id).eval()

    def synthesize(self, text):
        inputs = self.tokenizer(text, return_tensors="pt")
        with self.torch.no_grad():
            samples = self.model(**inputs).waveform[0].tolist()
        return pcm_to_wav(samples, self.model.config.sampling_rate)


def build(kind: str, **options) -> TTSAdapter:
    return REGISTRY[kind](**options)
