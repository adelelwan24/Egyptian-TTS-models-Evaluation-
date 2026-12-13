"""VoiceTut-TTS. API as shown on https://huggingface.co/mohammedaly22/VoiceTut-TTS"""
import tempfile
from pathlib import Path

from ..base import Audio, TTSAdapter, register


@register("voicetut")
class VoiceTutAdapter(TTSAdapter):
    def __init__(self, model_id="mohammedaly22/VoiceTut-TTS", speaker="Sarah"):
        from voicetut_tts import VoiceTutTTS
        self.tts = VoiceTutTTS.from_pretrained(model_id)
        self.speaker = speaker

    def synthesize(self, text):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "out.wav")
            self.tts.synthesize(text, speaker=self.speaker, output=str(out))
            return Audio(out.read_bytes())
