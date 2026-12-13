"""NAMAA-Egyptian-TTS (Chatterbox Multilingual with fine-tuned T3 weights).
Steps follow https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS"""
import tempfile
from pathlib import Path

from ..base import Audio, TTSAdapter, register


@register("namaa")
class NamaaAdapter(TTSAdapter):
    def __init__(self, model_id="NAMAA-Space/NAMAA-Egyptian-TTS", device="cpu",
                 reference_wav=None):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        weights = Path(snapshot_download(model_id), "t3_mtl23ls_v2.safetensors")
        self.model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        self.model.t3.load_state_dict(load_file(weights, device=device))
        self.model.t3.to(device).eval()
        self.reference_wav = reference_wav

    def synthesize(self, text):
        import torchaudio
        extra = {"audio_prompt_path": self.reference_wav} if self.reference_wav else {}
        wav = self.model.generate(text, language_id="ar", **extra)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "out.wav")
            torchaudio.save(str(out), wav.cpu(), self.model.sr)
            return Audio(out.read_bytes())
