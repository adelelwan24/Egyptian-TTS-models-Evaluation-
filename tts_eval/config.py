"""Paths, configs/models.json and the lines to speak."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def load_models():
    return _load("configs/models.json")


def load_lines():
    """The agent lines with their {placeholders} replaced by sample values."""
    values = _load("data/values.json")
    lines = _load("data/responses.json")
    for key, value in values.items():
        lines = [line.replace("{" + key + "}", value) for line in lines]
    return lines
