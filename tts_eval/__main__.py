"""Runs inside a model's environment (generate_reports.py starts it):
download the model, then build its report."""
import argparse
import sys


def main():
    try:
        import truststore
        truststore.inject_into_ssl()  # certificate checking stays on
    except ImportError:
        pass
    from .config import load_lines, load_models
    from .download import download
    from .report import build_report

    models = load_models()
    p = argparse.ArgumentParser(prog="python -m tts_eval")
    p.add_argument("model", choices=list(models))
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--download-only", action="store_true")
    a = p.parse_args()
    try:
        download(models[a.model]["downloads"])
        if a.download_only:
            return 0
        return int(bool(build_report(a.model, models[a.model], load_lines()[: a.limit])))
    except Exception as e:
        print(f"{a.model}: could not load ({type(e).__name__}: {e})")
        return 1


sys.exit(main())
