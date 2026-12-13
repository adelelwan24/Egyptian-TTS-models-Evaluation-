# Egyptian TTS comparison

Speaks customer-care agent lines with several TTS models and writes one HTML report per model.

## Run

    python generate_reports.py                          all models, 3 lines each
    python generate_reports.py voicetut-tts             one model
    python generate_reports.py voicetut-tts --limit 50  all 50 lines
    python generate_reports.py --download-only          set up and download, no audio

On Windows you can also double-click `run.bat`. Then open `reports/<model>.html`.

Needs Python 3.10+ and Git. The first run creates an environment per model, installs
packages and downloads weights (about 20 GB of disk, everything inside this folder).
Run the same command again to continue after a stop.

With an NVIDIA GPU the PyTorch models are loaded on it automatically (the CUDA build
of PyTorch is installed for you); otherwise they run on the CPU. tiny-voca runs on the
CPU: it is small and the CPU build of onnxruntime is installed.

## Layout

    generate_reports.py   the command: environments, logs, one process per model
    configs/models.json   per model: adapter, options, packages, files to download
    tts_eval/             download, report, and one adapter per model in models/
    data/                 agent lines, sample values, tiny-voca diacritics
    tools/                rebuild tiny-voca diacritics

Not in git, created by the run: `.envs/`, `models/`, `reports/`, `logs/`.

## Add a model

Add `tts_eval/models/<name>.py` with a class `Adapter(TTSAdapter)` that has
`synthesize(text) -> Audio`, and an entry in `configs/models.json`.

## Models

| Model | Notes |
|---|---|
| tiny-voca-arabic | Modern Standard Arabic voice, not Egyptian. Diacritics written by hand, not CATT. |
| voicetut-tts | Egyptian, speaker Sarah. Seconds per line on an RTX 3050, minutes on CPU. |
| namaa-egyptian-tts | Egyptian, Chatterbox built-in voice. It can stop a line early when it detects repetition (`forcing EOS` in its log), so listen for cut-off endings. |

Removed:

- **cairo-tts**: its weights are not publicly available. `mohammedaly22/Cairo-TTS` on
  Hugging Face (model and Space) answers 401 to anonymous requests, and the `cairo-tts`
  package has no other source for them. It can be added back if the author publishes
  them or grants access.

Prices and reference numbers in `data/values.json` are invented.
