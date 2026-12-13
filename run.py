"""Usage:  python run.py cairo-tts            (one report per model)
           python run.py cairo-tts --limit 3  (quick trial)
Writes reports/<model>.html and reports/audio/<model>/."""
import argparse
import html
import json
import sys
import time
from pathlib import Path

from tts_eval import build

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def fill(text, values):
    for key, val in values.items():
        text = text.replace("{" + key + "}", val)
    return text


def write_report(name, rows, done, total_lines, failures, total):
    title = html.escape(name)
    (ROOT / "reports" / f"{name}.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>'
        "body{font-family:sans-serif}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:8px;vertical-align:top}small{display:block;color:#666}"
        f"</style><h1>{title}</h1><p>{done - failures} of {total_lines} generated, "
        f"{failures} failed, {total:.1f} s synthesis time</p>"
        "<table><tr><th>#</th><th>Text</th><th>Audio</th></tr>"
        + "".join(rows) + "</table>", encoding="utf-8")


def run(name, spec, texts):
    settings = json.dumps(spec, sort_keys=True)
    spec = dict(spec)
    tts = build(spec.pop("type"), **spec)  # fails here, before any report is written
    folder = ROOT / "reports" / "audio" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows, failures, total = [], 0, 0.0
    for i, text in enumerate(texts, 1):
        said, shown = text, ""
        try:
            said = tts.prepare(text)
            if said != text:
                shown = f"<small>model input: {html.escape(said)}</small>"
            # reuse audio from an earlier run if the text and settings are unchanged
            note = folder / f"{i:03}.json"
            old = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
            if old.get("key") == [settings, said] and (folder / old["file"]).exists():
                took, file = old["took"], old["file"]
            else:
                start = time.perf_counter()
                audio = tts.synthesize(said)
                took, file = time.perf_counter() - start, f"{i:03}.{audio.ext}"
                (folder / file).write_bytes(audio.data)
                note.write_text(json.dumps({"key": [settings, said], "took": took, "file": file},
                                           ensure_ascii=False), encoding="utf-8")
            total += took
            cell = (f'<audio controls preload="none" src="audio/{name}/{file}">'
                    f"</audio><small>{took:.2f} s</small>")
        except Exception as e:  # one bad line must not stop the run
            failures += 1
            cell = f"<em>{html.escape(f'{type(e).__name__}: {e}')}</em>"
        rows.append(f'<tr><td>{i}</td><td dir="rtl">{html.escape(text)}{shown}</td><td>{cell}</td></tr>')
        write_report(name, rows, i, len(texts), failures, total)  # usable even if stopped
        print(f"\r{name}: {i}/{len(texts)}", end="", flush=True)
    print(f"\n{failures} failures -> {ROOT / 'reports' / (name + '.html')}")
    return failures


def main():
    models = load("configs/models.json")
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="+", choices=list(models))
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    values = load("data/values.json")
    texts = [fill(t, values) for t in load("data/responses.json")][: a.limit]
    failed = False
    for name in a.model:
        try:
            failed |= bool(run(name, models[name], texts))
        except Exception as e:
            failed = True
            print(f"{name}: could not load ({type(e).__name__}: {e})")
    sys.exit(failed)


if __name__ == "__main__":
    main()
