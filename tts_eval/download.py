"""Fetch model files into models/. Files already there are not downloaded again."""
import time

from .config import ROOT

ATTEMPTS = 10


def download(items):
    from huggingface_hub import snapshot_download
    for item in items:
        print(f"Checking {item['repo']}", flush=True)
        # without "dir" the files go to the Hugging Face cache, moved into models/ by HF_HOME
        target = ROOT / item["dir"] if "dir" in item else None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                snapshot_download(item["repo"], allow_patterns=item.get("files"), local_dir=target)
                break
            except Exception as e:  # a dropped connection: the next attempt resumes
                if attempt == ATTEMPTS:
                    raise
                print(f"Download interrupted ({type(e).__name__}), retrying in 30 s "
                      f"({attempt}/{ATTEMPTS})", flush=True)
                time.sleep(30)
