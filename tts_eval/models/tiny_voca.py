"""Adapter for the local tiny-voca-arabic ONNX model (MSA voice, 24 kHz).

Needs numpy and onnxruntime. Diacritics come from diacritics.jsonl; any phrase
not in that file needs the CATT diacritizer (package catt_tashkeel).
"""
import importlib
import os
import re
import sys
import types
from pathlib import Path

from ..base import TTSAdapter, pcm_to_wav
from ..config import ROOT

# The model skips Latin letters, so names are spelled out in Arabic.
NAMES = {
    "Super Pass Streaming": "سوبر باس ستريمنج", "Essential+": "إسنشال بلس",
    "Advance+": "أدفانس بلس", "Prime+": "برايم بلس", "Watch IT": "واتش إت",
    "RED": "ريد", "VIP": "في آي بي", "TOD": "تود", "OSN": "أو إس إن",
}


def load_front_end(repo: Path):
    """Import repo/code as a package ("code" itself clashes with the stdlib)."""
    sys.dont_write_bytecode = True  # leave the model repo untouched
    package = types.ModuleType("tiny_voca_ar")
    package.__path__ = [str(repo / "code")]
    sys.modules["tiny_voca_ar"] = package
    return (importlib.import_module("tiny_voca_ar.text"),
            importlib.import_module("tiny_voca_ar.numbers"))


class Adapter(TTSAdapter):
    def __init__(self, repo: str = "models/tiny-voca-arabic",
                 diacritics: str = "data/diacritics.jsonl",
                 speed: float = 1.0):
        import numpy as np
        import onnxruntime as ort
        repo_path = (ROOT / repo).resolve()
        cache = ROOT / diacritics
        if cache.exists():
            os.environ["TINY_VOCA_DIACRITIZED"] = str(cache)
        self.np, self.speed = np, speed
        self.text, self.numbers = load_front_end(repo_path)
        # the GPU is used only if a CUDA build of onnxruntime is installed
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(
            str(repo_path / "onnx" / "model.onnx"), providers=providers)
        self.device = "cuda" if self.session.get_providers()[0].startswith("CUDA") else "cpu"

    def _digits(self, s):
        return " ".join(self.numbers.ONES[int(d)] for d in s)

    def prepare(self, text):
        text = text.replace("‎", "")
        for latin, arabic in NAMES.items():
            text = text.replace(latin, arabic)

        def code(m):  # USSD codes such as *868*2*...#
            parts = []
            for tok in re.findall(r"[*#]|\d+|[^*#\d]+", m.group()):
                if tok == "*":
                    parts.append("نجمة")
                elif tok == "#":
                    parts.append("مربع")
                else:
                    parts.append(self._digits(tok) if tok.isdigit() else tok)
            return " ".join(parts)

        text = re.sub(r"\*[^\s]*#", code, text)
        # phone and reference numbers are read digit by digit
        text = re.sub(r"(?<!\d)(?:0\d+|\d{5,})", lambda m: self._digits(m.group()), text)
        text = self.numbers.expand_numbers(text.replace("ـ", ""))
        text = re.sub(r"(?<!\S)([وب]) ", r"\1", text)  # re-attach و and ب
        return re.sub(r"\s+([،.؟!])", r"\1", text)

    def synthesize(self, text):
        np = self.np
        one = lambda v: np.array([v], dtype=np.float32)
        chunks = []
        for sentence in re.split(r"(?<=[.؟!…])\s+", text):
            ph = self.text.phonemize(sentence)
            audio, _ = self.session.run(None, {
                "tokens": np.array([ph.ids], dtype=np.int64),
                "stress": np.array([ph.stress], dtype=np.int64),
                "voice": np.array([0], dtype=np.int64),
                "speed": one(self.speed), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
            chunks.append(audio[0])
        return pcm_to_wav(np.concatenate(chunks), 24000)
