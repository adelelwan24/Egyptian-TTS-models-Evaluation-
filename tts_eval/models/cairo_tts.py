"""Cairo-TTS. API as shown on https://huggingface.co/mohammedaly22/Cairo-TTS"""
import tempfile
from pathlib import Path

from ..base import Audio, TTSAdapter, register


@register("cairo_tts")
class CairoTTSAdapter(TTSAdapter):
    def __init__(self, model_id="mohammedaly22/Cairo-TTS", voice="malak", device="cpu"):
        from cairo_tts import CairoTTS
        self.tts = CairoTTS.from_pretrained(model_id, device=device)
        self.voice = voice

    def synthesize(self, text):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "out.wav")
            self.tts.save(text, str(out), voice=self.voice)
            return Audio(out.read_bytes())
