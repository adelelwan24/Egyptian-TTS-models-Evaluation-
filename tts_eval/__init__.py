"""Model-agnostic TTS evaluation: one adapter per model, one report per model."""
from .base import REGISTRY, Audio, TTSAdapter, build, register
from . import models  # noqa: F401  (registers the model adapters)
