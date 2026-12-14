# SAMVAAD – online speech-to-speech translation (7 languages)

English · Hindi · Punjabi · Bengali · Tamil · Telugu · Marathi.
Pipeline: **mic → Silero VAD → ASR → machine translation → TTS**, every stage timed.
All "online" stages are cloud APIs called from your laptop; open-source models (faster-whisper, IndicTrans2) are used
only as an offline GPU baseline (Colab/Kaggle) for the comparison in the report.

| Stage | Providers (selectable in the UI and in every benchmark) |
|---|---|
| ASR | `groq` (Whisper-large-v3-turbo) · `sarvam` (Saaras) |
| MT | `sarvam` (sarvam-translate) · `sarvam-mayura` · `google` (Cloud Translation, optional) |
| TTS | `auto` = Edge-TTS, Sarvam Bulbul for Punjabi (no Edge voice exists) · `edge` · `sarvam` |

## Setup (Windows, from `samvaad/`)
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # then paste your keys:  GROQ_API_KEY=...   SARVAM_API_KEY=...
```
Keys: Groq (console.groq.com) and Sarvam (dashboard.sarvam.ai). `GOOGLE_API_KEY` is optional. Free tiers are small
and change; the benchmark scripts throttle and cache so a quota is not wasted. `silero_vad.onnx` is included.
On Windows set `PYTHONUTF8=1` so Indic text prints correctly.

## Run the live demo
```
.venv\Scripts\python server.py          # http://localhost:8000  (mic needs localhost or HTTPS)
```
Features: auto-detect source language · swap button and **conversation mode** (auto-swap each turn) · **broadcast**
to all languages · typed input · provider selectors · VAD silence slider · live latency bar per utterance ·
mic muted while the translation plays (no feedback loop) · CSV export of the session.
Every utterance is also appended to `results/live_log.jsonl`.

**Sign → speech:** run `server.py`, then in the sign dashboard (`python web/live.py --models models`) pick a language
next to *Speak*. The decoded sentence is translated and spoken by SAMVAAD (falls back to the browser voice if the server is off).
ISL labels are English words, so the source language is `en`.

## Experiments for the report  (run from `samvaad/`; every script resumes and writes `results/*.jsonl`)
| # | Command | Produces |
|---|---|---|
| E1 E2 E5 | `python -m bench.run_pipeline --n 12` | stage latency, WER/CER, end-to-end chrF (one ASR call per clip) |
| E3 | `python -m bench.eval_mt --n 50 --mt sarvam --extra` (repeat with `--mt sarvam-mayura`) | BLEU / chrF++ / latency |
| E4 | `python -m bench.eval_tts_roundtrip --n 10 --asr sarvam` | TTS → ASR round-trip WER, TTS latency |
| E6 | `python -m bench.eval_noise --langs en,hi --n 8 --asr sarvam` | WER vs SNR and 8 kHz phone band |
| E7 | `python -m bench.eval_vad --n 20` (no API needed) | % sentences cut vs. end-of-speech silence |
| E8 | `python -m bench.make_colab_bundle`, run `notebooks/colab_baselines.ipynb` on a GPU, copy `pipeline_colab.jsonl` and `mt_colab.jsonl` into `results/` | open-source vs cloud |
| E9 | `python -m bench.eval_concurrency --sessions 1,3,5,10` | latency/failures under load |
| all | `python -m bench.make_report` | `results/report/tables.md`, `results/figures/*.png` |

Different provider combination? add `--asr/--mt/--tts` (and `--tag name`) to `run_pipeline` – tags become separate
rows/series in the report. Test data: Google **FLEURS** audio and its parallel **FLORES** sentences (the same sentence id
exists in all 7 languages), streamed on demand – nothing large is downloaded.

## How latency is defined
`e2e = end-of-speech wait (VAD min-silence) + queue wait + ASR + MT + TTS`. The TTS figure is the time until the full
audio is received (first-byte time is also logged); nothing is streamed yet, so first-audio latency could be cut further.

## Caveats (state these in the report)
Cloud latency depends on your network and the provider's load; use p50/p95 over many runs, not one run. Whisper-class
ASR is expected to be weaker on Punjabi/Marathi/Bengali than on Hindi. Edge-TTS is an unofficial endpoint.
The unofficial free Google Translate endpoint was blocked on the development network, so the `google` provider uses the
official (keyed) API and is optional.
