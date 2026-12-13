# Egyptian TTS comparison

Speaks the 50 customer-care agent lines with several TTS models and writes one HTML report per model.

## Run

    python generate_reports.py                         all models
    python generate_reports.py cairo-tts               one model
    python generate_reports.py voicetut-tts --limit 3  quick trial

Needs Python 3.10+ and, for voicetut-tts, Git. The first run installs packages and
downloads model weights. Run the same command again to continue after a stop.

## Layout

    generate_reports.py  environments, downloads, logs, then run.py
    run.py             builds one report
    configs/           model list, voices, CPU or GPU
    tts_eval/base.py   the adapter interface and generic adapters
    tts_eval/models/   one adapter per model
    data/              agent lines, sample values, tiny-voca diacritics
    tools/             rebuild tiny-voca diacritics
    models/            local tiny-voca files
    reports/           <model>.html and audio/<model>/

## Add a model

Add a file in tts_eval/models/ with a class that has synthesize(text) -> Audio,
import it in tts_eval/models/__init__.py, and add an entry to configs/models.json.

## Status

- tiny-voca-arabic: run successfully. MSA voice; diacritics written by hand, not CATT.
- cairo-tts, voicetut-tts, namaa-egyptian-tts: adapters written from their model cards, not yet run.
- Prices and reference numbers in data/values.json are invented.
