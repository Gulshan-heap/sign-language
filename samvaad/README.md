# SAMVAAD – multilingual speech & sign-language translation

One server, one web page, three ways in:

* **Speech ⇄ speech** in 11 languages: English, Hindi, Punjabi, Bengali, Tamil, Telugu, Marathi (core set, fully
  benchmarked) + Gujarati, Kannada, Malayalam, Urdu (extended set, smaller benchmark).
* **Sign language → speech**: the ISL (51 words) / ASL (23 words + A–Z) recogniser from this repository, mounted at
  `/sign/`; the decoded sentence is translated and spoken in any of the 11 languages.
* **Typed text → speech** (fallback input).

```
 mic ─► Silero VAD ─► ASR ──────────┐
                                    ├─► machine translation ─► TTS (streamed) ─► speaker
 camera ─► MediaPipe ─► sign model ─┘        (11 languages)
```

| Stage | Providers | Default (`auto`) |
|---|---|---|
| ASR | Sarvam Saaras, Groq Whisper-large-v3-turbo | Sarvam first, Groq on failure (decided by experiment E2b) |
| MT | Sarvam-Translate, Sarvam Mayura, Google Cloud (optional key), MyMemory (no key) | tried in that order |
| TTS | Edge neural voices (streamed), Sarvam Bulbul | Edge; Bulbul for Punjabi; each falls back to the other |

**Reliability features:** per-language provider routing · automatic fallback (logged and shown in the UI) · retry with
exponential backoff on 429/5xx · in-order utterance queue · microphone muted during playback (no echo loop) ·
streaming TTS (playback starts at the first audio chunk) · every request timed and appended to `results/live_log.jsonl`.

## Setup (Windows, from `samvaad/`)
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # GROQ_API_KEY=...  SARVAM_API_KEY=...   (GOOGLE_API_KEY optional)
set PYTHONUTF8=1            # Indic text in the console
.venv\Scripts\python server.py        # http://localhost:8000   (camera/mic need localhost or HTTPS)
```
`silero_vad.onnx` is included. The sign module needs `../models` (shipped in this repo); if it cannot load, the speech
part still runs and the Sign tab explains why.

## Using the app
* **Speech tab** – source (or Auto-detect) and target language, ⇄ swap, *conversation mode* (auto-swap each turn),
  *All languages* broadcast, provider pickers, **voice (female/male) and speaking rate**, end-of-speech silence slider,
  per-utterance latency bar (wait / ASR / MT / TTS, first-audio time), fallback warnings, **romanized subtitles**
  ("आप कैसे हैं" → "aap kaise hain"), optional **sign animation** of what was said, CSV and **PDF transcript** export.
* **Sign → Speech tab** – the camera dashboard; pick a language next to *Speak*. Joined model labels (e.g. `thankyou`,
  `trainticket`) are turned into plain English before translation.
* **Speech → Sign tab** – type (any language) and see the sentence as ISL signs (skeleton animation of recorded
  keypoints); sign-library checklist showing which of the 51 words are recorded.
* **Conversation room tab** – everyone joins a room code from their own phone/laptop, picks a language and voice, and
  hears the others in their own language (one ASR pass, one MT+TTS per listener language). QR code to join; PDF export.
* **Results tab** – architecture, live usage statistics (`/api/stats`) and all benchmark figures.

### Inviting other people (conversation room on other phones / laptops)
**Over the Internet – recommended, works on mobile data, no shared Wi-Fi needed:**
```
.venv\Scripts\python server.py --public
```
It starts a free Cloudflare quick tunnel (no account; `cloudflared.exe` is downloaded once into `samvaad/bin/`, or
install it yourself with `winget install --id Cloudflare.cloudflared`) and prints a link like
`https://random-words.trycloudflare.com/?key=…`. Open that link on the laptop too, create a room, and share the room
link / QR code. The `key` protects your API credits: without it every page and WebSocket is refused. The address
changes every time the server starts; the laptop must stay on and online during the session.

**Same Wi-Fi only:** `python server.py --lan` → `https://<laptop-ip>:8443` with a self-signed certificate (accept the
warning once; allow Python through the Windows firewall on *Private* networks).

### Sign animation library (Speech → Sign) – ISL and ASL
Built automatically from public research datasets (keypoints only, no video stored), credits in
`sign_library/CREDITS.md`:
```
.venv\Scripts\python tools\build_signlib.py isl     # INCLUDE (AI4Bharat, Zenodo, CC BY 4.0) – no account needed
.venv\Scripts\python tools\build_signlib.py asl     # Google Isolated Sign Language Recognition (Kaggle "asl-signs")
```
ISL reads only the ~51 needed videos out of the 57 GB archive (HTTP range requests), extracts MediaPipe keypoints,
trims the idle frames and keeps the clearest clip per word (test-split clips first). ASL needs a Kaggle API token
(kaggle.com → Settings → API → *Create New Token* → save as `%USERPROFILE%\.kaggle\kaggle.json`) and the competition
rules accepted once at kaggle.com/competitions/asl-signs/rules. Your own recordings always take priority.

### Recording your own signs (optional, overrides the dataset clip)
*Speech → Sign* tab → click a word in the library → **Record (3 s)** and sign it once (or **Upload video** of the
sign). Only keypoints are saved (no video), into `own_clips/isl/train/`; the newest clip per word is used. Recording
does not depend on the model recognising the sign. 51 words ≈ 10–15 minutes for one person. The same clips can later be
used to fine-tune the recogniser.

### Romanization
`translit.py` romanizes 8 Brahmic scripts with one table (they share the Unicode layout), plus Hindi-style schwa
deletion (करना → karnaa, not karanaa) and Tamil/Malayalam voicing rules (நன்றி → nandri). Urdu is not romanized.

## Experiments (run from `samvaad/`; every script resumes, writes `results/*.jsonl`)
| # | Command | Measures |
|---|---|---|
| E1 E2 E5 | `python -m bench.run_pipeline --n 8` | stage latency, ASR WER/CER, end-to-end chrF (one ASR call per clip) |
| E2b | `python -m bench.eval_noise --asr sarvam --langs all --n 8 --conds clean` | ASR provider comparison → routing |
| E3 | `python -m bench.eval_mt --n 10 --mt sarvam` | BLEU / chrF++ / latency, 12 directions |
| E4 | `python -m bench.eval_tts_roundtrip --n 5 --asr sarvam` | TTS intelligibility (TTS → ASR) and latency |
| E6 | `python -m bench.eval_noise --asr sarvam --langs en,hi --n 5` | WER vs SNR (white noise) and 300–3400 Hz phone band |
| E7 | `python -m bench.eval_vad --n 20` (offline) | % sentences cut vs end-of-speech silence → default 800 ms |
| E8 | `python -m bench.make_colab_bundle`, run `notebooks/colab_baselines.ipynb` on a GPU, copy the two `*_colab.jsonl` into `results/` | open-source (faster-whisper + IndicTrans2) vs cloud |
| E9 | `python -m bench.eval_concurrency --sessions 1,3,5` | latency under concurrent users |
| ext | `python -m bench.run_pipeline --langs ext --n 3 --asr sarvam --tag sarvam-extended` | the 4 extended languages |
| all | `python -m bench.make_report` | `results/report/tables.md`, `results/figures/*.png` |

`--langs`: `all` = 7 core languages, `ext` = English + 4 extended, `every` = all 11, or a list (`en,hi`).
Test data: Google **FLEURS** audio and its parallel **FLORES** sentences (same sentence id in every language),
streamed on demand. Unit tests (offline): `python -m pytest -q`.

## Definitions
* `first_audio_ms = VAD wait + queue + ASR + MT + first TTS chunk`  (what the listener feels)
* `e2e_ms = VAD wait + queue + ASR + MT + complete TTS`
* Latency tables exclude requests that hit a rate limit and were retried (counted in a separate column).

## Known limitations (state them in the report)
* Cloud latency depends on network and provider load: report p50/p95 over many runs, not single runs.
* Samples are small (5–10 per cell) because of free-tier quotas; numbers are indicative, not definitive.
* Groq free tier: 100 requests/day; Sarvam: prepaid credits. Edge-TTS is an unofficial endpoint.
* The sign model knows 51 ISL / 23 ASL words; sentences are word sequences, not ISL grammar.
* Data-quality incidents found and fixed during the project (keep them in the report – they show method):
  rate-limited requests polluting latency → excluded and flagged; FLEURS duplicate sentences inflating counts →
  de-duplicated; telephone-band simulation aliasing (no anti-alias filter) → replaced by an FFT band-pass, the invalid
  rows were moved to `results/noise_phone_INVALID_aliased.jsonl` and re-measured.
