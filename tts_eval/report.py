"""Speak the lines with one model: reports/<model>.html and reports/audio/<model>/."""
import html
import json
import time

from .base import build
from .config import ROOT


def write_report(name, device, rows, total_lines, failures, total):
    title = html.escape(name)
    (ROOT / "reports" / f"{name}.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>'
        "body{font-family:sans-serif}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:8px;vertical-align:top}small{display:block;color:#666}"
        f"</style><h1>{title}</h1><p>{len(rows) - failures} of {total_lines} generated, "
        f"{failures} failed, {total:.1f} s synthesis time, model on {device}</p>"
        "<table><tr><th>#</th><th>Text</th><th>Audio</th></tr>"
        + "".join(rows) + "</table>", encoding="utf-8")


def build_report(name, spec, lines):
    """Return the number of lines that failed. Raises if the model cannot load."""
    settings = json.dumps([spec["adapter"], spec["options"]], sort_keys=True)
    tts = build(spec["adapter"], **spec["options"])
    print(f"{name}: model loaded on {tts.device}", flush=True)
    folder = ROOT / "reports" / "audio" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows, failures, total = [], 0, 0.0
    for i, text in enumerate(lines, 1):
        shown = ""
        try:
            said = tts.prepare(text)
            if said != text:
                shown = f"<small>model input: {html.escape(said)}</small>"
            # reuse audio from an earlier run if the text, settings and device are unchanged
            key = [settings, tts.device, said]
            note = folder / f"{i:03}.json"
            old = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
            if old.get("key") == key and (folder / old["file"]).exists():
                took, file = old["took"], old["file"]
            else:
                start = time.perf_counter()
                audio = tts.synthesize(said)
                took, file = time.perf_counter() - start, f"{i:03}.{audio.ext}"
                (folder / file).write_bytes(audio.data)
                note.write_text(json.dumps({"key": key, "took": took, "file": file},
                                           ensure_ascii=False), encoding="utf-8")
            total += took
            cell = (f'<audio controls preload="none" src="audio/{name}/{file}">'
                    f"</audio><small>{took:.2f} s</small>")
        except Exception as e:  # one bad line must not stop the run
            failures += 1
            cell = f"<em>{html.escape(f'{type(e).__name__}: {e}')}</em>"
        rows.append(f'<tr><td>{i}</td><td dir="rtl">{html.escape(text)}{shown}</td><td>{cell}</td></tr>')
        write_report(name, tts.device, rows, len(lines), failures, total)  # usable even if stopped
        print(f"{name}: {i}/{len(lines)}", flush=True)
    print(f"{failures} failures -> {ROOT / 'reports' / (name + '.html')}")
    return failures
