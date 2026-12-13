"""Rebuild data/diacritics.jsonl (tiny-voca only) from data/diacritized.txt."""
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import fill, load  # noqa: E402
from tts_eval import build  # noqa: E402

tts = build("tiny_voca")
af = tts.text.af
values = load("data/values.json")
lines = [tts.prepare(fill(t, values)) for t in load("data/responses.json")]
marked = (ROOT / "data/diacritized.txt").read_text(encoding="utf-8").strip().split("\n")
assert len(lines) == len(marked), (len(lines), len(marked))

bare = lambda s: af.strip_marks(unicodedata.normalize("NFC", s))
cache, bad = {}, 0
for n, (plain, dia) in enumerate(zip(lines, marked), 1):
    a, b = af.split_phrases(plain), af.split_phrases(dia)
    if [(bare(p), m) for p, m in a] != [(bare(p), m) for p, m in b]:
        bad += 1
        print("mismatch on line", n)
        continue
    for (p, _), (d, _) in zip(a, b):
        cache[p] = d
with open(ROOT / "data/diacritics.jsonl", "w", encoding="utf-8") as f:
    for p, d in cache.items():
        f.write(json.dumps({"p": p, "d": d}, ensure_ascii=False) + "\n")
print(len(cache), "phrases,", bad, "mismatched lines")
sys.exit(bool(bad))
