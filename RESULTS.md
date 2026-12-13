# Model results

Each model spoke the same 50 customer-care agent lines. All three finished with 0 failures.

Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU for voicetut-tts and
namaa-egyptian-tts, CPU for tiny-voca-arabic.

## Speed

| Model | Voice | Device | Avg per line | Slowest line | Total generation | Total audio | Generation / audio |
|---|---|---|---|---|---|---|---|
| tiny-voca-arabic | Modern Standard Arabic, not Egyptian | CPU | 0.19 s | 0.46 s | 9 s | 386 s | 0.02 |
| voicetut-tts | Egyptian, speaker Sarah | GPU | 5.37 s | 7.62 s | 269 s | 344 s | 0.78 |
| namaa-egyptian-tts | Egyptian, Chatterbox built-in voice | GPU | 6.77 s | 18.18 s | 339 s | 243 s | 1.39 |

Generation / audio below 1 means the audio is produced faster than it plays.
Times are per whole line and do not include loading the model.

## Possible cut-off lines (namaa-egyptian-tts)

The model forced an early stop (`forcing EOS`, token repetition) on 7 lines:

| Line | namaa-egyptian-tts | voicetut-tts | tiny-voca-arabic |
|---|---|---|---|
| 4 | 5.2 s | 7.2 s | 7.5 s |
| 12 | 6.7 s | 10.1 s | 10.4 s |
| 25 | 1.7 s | 1.9 s | 1.7 s |
| 27 | 4.7 s | 5.2 s | 5.6 s |
| 34 | 8.8 s | 11.8 s | 13.2 s |
| 39 | 5.7 s | 8.4 s | 8.7 s |
| 44 | 7.0 s | 8.4 s | 8.3 s |

Lines 4, 12, 34 and 39 are the ones to check first. A shorter clip does not prove a
cut-off, because namaa-egyptian-tts audio is shorter than the others overall.

## Not assessed

Pronunciation, naturalness and dialect have not been judged by listening.

## Not run

cairo-tts: its weights are not publicly available (see [README](README.md)).

## Reports

- [tiny-voca-arabic](reports/tiny-voca-arabic.html)
- [voicetut-tts](reports/voicetut-tts.html)
- [namaa-egyptian-tts](reports/namaa-egyptian-tts.html)
