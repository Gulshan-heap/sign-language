# SAMVAAD – Multilingual Speech & Sign Language Translation

**SAMVAAD** ("dialogue") translates between **speech in 11 languages**, **text** and **sign language (ISL / ASL)** in real
time, from one web app. Speak Hindi and hear Tamil; sign in Indian Sign Language and hear it in Punjabi; type English and
watch it signed; or put several people on their own phones into one conversation room, each hearing the others in their
own language.

Minor Project, B.Tech Electrical Engineering (3rd year), Dr. B. R. Ambedkar National Institute of Technology Jalandhar.
Team: Anand Ram (24126003), Animesh Raj (24126004), Ansh Kharbanda (24126008), Gulshan Kumar (24126011).
Guide: Dr. Bhukya Nageswar Rao, Assistant Professor, Department of Electrical Engineering.

```
             ┌───────────── INPUT ─────────────┐               ┌────────────── OUTPUT ──────────────┐
 Speech  ──► Silero VAD ─► ASR (Sarvam/Groq) ─┐                    ┌─► Speech (neural TTS, streamed)
 Text    ────────────────────────────────────►├─► Translation ─────┼─► Text + romanized subtitles
 Sign    ──► MediaPipe ─► sign transformer ──►┘   (11 languages,   ├─► Sign animation (ISL / ASL)
 (camera)                                         auto fallback)   └─► Conversation-room members
```

## Contents
- [Highlights](#highlights) · [Quick start](#quick-start) · [Using the app](#using-the-app) · [Languages](#languages)
- [Results](#results) · [Architecture](#architecture) · [Repository structure](#repository-structure)
- [Experiments & report](#experiments--report) · [Sign-language recogniser](#sign-language-recogniser)
- [APIs](#apis) · [Data sources & credits](#data-sources--credits) · [Limitations](#limitations) · [Troubleshooting](#troubleshooting)

## Highlights

| | |
|---|---|
| **Speech ⇄ speech** | 11 languages · auto language detection · conversation mode (two people, one device) · broadcast to every language · streamed speech output |
| **Sign → speech** | ISL (51 words) and ASL (23 words + A–Z fingerspelling) recognised from the webcam, translated and spoken in any language |
| **Speech → sign** | Any language → English → ISL/ASL skeleton animation; ISL library of all 51 words built from the INCLUDE dataset |
| **Conversation rooms** | Several devices in one room, each person in their own language; join by link or QR code, over the Internet (`--public`) or Wi-Fi (`--lan`) |
| **Readability** | Romanized subtitles for 8 Indic scripts ("आप कैसे हैं" → *aap kaise hain*), Urdu right-to-left, voice gender and speaking rate |
| **Reliability** | Per-language provider routing chosen from measurements · automatic fallback when a provider fails or runs out of credit · retry with backoff · echo suppression |
| **Measured** | 9 benchmark experiments (latency, accuracy, noise, VAD, concurrency) with scripts that regenerate every table and figure · 32 unit tests |
| **Private** | Camera video is processed in memory and never stored; the sign library keeps keypoints only |

## Quick start

Requirements: Windows/macOS/Linux, Python 3.12, a microphone and a webcam, Internet (cloud speech services).

```bash
cd samvaad
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                      # add GROQ_API_KEY=... and SARVAM_API_KEY=...
python server.py                            # → http://localhost:8000
```

| Mode | Command | Who can use it |
|---|---|---|
| This computer | `python server.py` | `http://localhost:8000` |
| Internet (phones on mobile data, other cities) | `python server.py --public` | prints `https://<random>.trycloudflare.com/?key=…` – share it; the key protects your API credits |
| Same Wi-Fi | `python server.py --lan` | `https://<laptop-ip>:8443` (self-signed certificate) |

API keys: [Groq](https://console.groq.com) (free tier, 100 requests/day for Whisper) and [Sarvam AI](https://dashboard.sarvam.ai)
(₹100 free credit). Optional: `GOOGLE_API_KEY`. Set `PYTHONUTF8=1` on Windows so Indic text prints correctly.
Details: [samvaad/README.md](samvaad/README.md).

The original stand-alone sign-language dashboard still works on its own: `python web/live.py --models models`
(see [Sign-language recogniser](#sign-language-recogniser)).

## Using the app

One page, five tabs (bottom tab bar on phones):

| Tab | What you do |
|---|---|
| 🎙 **Speech** | Pick *I speak* / *Translate to*, tap the mic, speak a sentence and pause. Each card shows original + translation side by side, romanization, and where the time went (pause · recognition · translation · speech). Type instead of speaking if you prefer. ⚙ settings: voice, speaking rate, providers, end-of-speech pause. PDF / CSV export. |
| 🤟 **Sign → Speech** | Sign in front of the camera; choose a language next to *Speak* to hear the sentence translated. |
| ✋ **Speech → Sign** | Choose ISL or ASL, type a sentence in any language, watch it signed. Library checklist (✓ recorded by you, ● from dataset); **Record (3 s)** or upload a video to add/replace a sign. |
| 👥 **Room** | Name, language, voice, room code → join; share the link or QR code. Everyone hears the others in their own language. PDF transcript. |
| 📊 **Results** | Architecture, live usage statistics, all benchmark figures (tap to enlarge). |

## Languages

| Language | Speech in (ASR) | Translation | Speech out (voice) | Romanized |
|---|---|---|---|---|
| English | Sarvam / Groq | ✓ | Edge (Neerja / Prabhat) | – |
| Hindi | ✓ | ✓ | Edge (Swara / Madhur) | ✓ |
| Punjabi | ✓ | ✓ | Sarvam Bulbul (no Edge voice exists) | ✓ |
| Bengali | ✓ | ✓ | Edge | ✓ |
| Tamil | ✓ | ✓ | Edge | ✓ |
| Telugu | ✓ | ✓ | Edge | ✓ |
| Marathi | ✓ | ✓ | Edge | ✓ |
| Gujarati · Kannada · Malayalam | ✓ | ✓ | Edge | ✓ |
| Urdu | ✓ | ✓ | Edge | – (Perso-Arabic script) |
| **ISL** (sign) | 51 words recognised | via English | 51 words animated | – |
| **ASL** (sign) | 23 words + A–Z recognised | via English | 23 words (after `build_signlib.py asl`) | – |

The first 7 are the *core* languages of the full benchmark; Gujarati, Kannada, Malayalam and Urdu were added later and
benchmarked on a smaller sample. Adding a language is one entry in [samvaad/config.py](samvaad/config.py).

## Results

Measured with the scripts in [samvaad/bench](samvaad/bench) on Google FLEURS audio and FLORES sentences (same sentence in
every language). Samples are small (3–10 per cell, limited by free-tier quotas): treat the numbers as indicative.
Full tables: `samvaad/results/report/tables.md`; figures: `samvaad/results/figures/`.

**Speech recognition – word error rate (lower is better), same clips for both providers (E2b)**

| | en | hi | pa | bn | ta | te | mr | gu | kn | ml | ur |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sarvam Saaras | 5.2 % | **4.5 %** | **11.6 %** | **10.8 %** | **15.6 %** | **10.3 %** | **17.1 %** | 5.5 % | 6.2 % | 11.9 % | 17.0 % |
| Groq Whisper-large-v3-turbo | **4.5 %** | 28.4 % | 91.8 % | 84.0 % | 64.2 % | 68.3 % | 82.6 % | – | – | – | – |

→ The app routes recognition to Sarvam first (≈360 ms per utterance, ~6× faster than Groq on English) and uses Groq as fallback.

**Translation quality – chrF++ on FLORES sentences, Sarvam-Translate (E3, higher is better)**

| | hi | pa | bn | ta | te | mr |
|---|---|---|---|---|---|---|
| English → X | 67.5 | 58.6 | 44.6 | 54.5 | 60.8 | 52.0 |
| X → English | 59.8 | 57.4 | 52.1 | 52.9 | 48.6 | 55.2 |

Median translation time 0.7–0.9 s per sentence. End-to-end (speech → translated text) chrF for the extended languages:
en→gu 57.7, en→kn 47.4, en→ml 41.2, gu→en 75.5, kn→en 56.7, ml→en 58.0, ur→en 34.9.

**Other findings**

| Experiment | Result |
|---|---|
| E1 Latency | TTS was the largest stage (2–3.6 s for the whole clip) → streaming: first audio ≈ 0.9 s after the text appears |
| E4 Speech synthesis | TTS → ASR round trip: 6–13 % WER → synthesized speech is intelligible in every language |
| E6 Noise | WER ≤ 7.4 % down to 5 dB SNR; at 0 dB English 32.7 %, Hindi 10.5 %; 300–3400 Hz telephone band ≈ 4 % |
| E7 End-of-speech pause | 600 ms cuts 10–30 % of sentences in two, 800 ms 0–20 %, 1000 ms 0–10 % → default 800 ms |
| E9 Concurrent users | 1 / 3 / 5 users: median 3.5 / 3.9 / 5.8 s, p95 up to 10.2 s, 100 % success |
| Sign recognition | ISL 94.6 % / ASL 86.3 % top-1 on held-out test clips ([details](#models-and-accuracy)) |
| Fallback | With the Sarvam key deliberately broken the pipeline still translated and spoke (Groq ASR → MyMemory MT → Edge TTS) |

## Architecture

```
 Browser (one page)                               SAMVAAD server (FastAPI, one process)
 ─────────────────                                ─────────────────────────────────────
 mic → AudioWorklet 16 kHz PCM ══ WebSocket /ws ══► Silero VAD ─► ASR ─► MT ─► TTS ──► streamed MP3 chunks ══► speaker
 typed text ──────────── POST /api/translate_text ──────────────────► MT ─► TTS
 camera JPEG frames ───── POST /sign/api/frame ───► MediaPipe ─► segmenter ─► word transformer (Flask app, mounted)
 room member ══════════ WebSocket /ws/room ══════► 1 × ASR, then MT+TTS once per listener language ══► every member
 text ────────────────── POST /api/to_signs ──────► → English ─► word→sign lookup ─► keypoint animation (canvas)
```

* **Providers** behind small interfaces ([samvaad/providers](samvaad/providers)): ASR – Sarvam Saaras, Groq Whisper;
  MT – Sarvam-Translate, Sarvam Mayura, Google Cloud (optional), MyMemory (no key); TTS – Edge neural voices, Sarvam Bulbul.
  `auto` = measured per-language routing + fallback chain; naming a provider disables both (used by benchmarks).
* **One pipeline** ([samvaad/pipeline.py](samvaad/pipeline.py)) is used by the live app *and* every benchmark, so the
  measured latency is the latency users get.
* **VAD** ([samvaad/vad.py](samvaad/vad.py)): Silero v5 ONNX state machine; end-of-speech pause configurable.
* **Romanization** ([samvaad/translit.py](samvaad/translit.py)): one table for 8 Brahmic scripts (shared Unicode
  layout) + Hindi-style schwa deletion + Tamil/Malayalam voicing rules.
* **Sign recogniser** ([slr/](slr), [web/live.py](web/live.py)): unchanged Flask app mounted at `/sign/`.
* **Security**: in `--public` mode an ASGI middleware requires an access key on every request and WebSocket.

## Repository structure

```
samvaad/                     SAMVAAD speech + sign translation system (see samvaad/README.md)
  server.py                    FastAPI server: speech WebSocket, rooms, sign mount, stats, --public / --lan
  pipeline.py                  ASR → MT → TTS, timed (shared by app and benchmarks)
  providers/                   asr.py, mt.py, tts.py, chain.py (routing + fallback), base.py (HTTP retry)
  config.py                    11-language registry, voices, routing table
  vad.py  audio.py  streaming.py  rooms.py  signlib.py  translit.py  public.py  metrics.py
  web/index.html               the single-page app (5 tabs, mobile layout)
  bench/                       experiments E1–E9 + make_report.py (tables + figures)
  tools/build_signlib.py       builds the ISL/ASL animation library from public datasets
  sign_library/                ISL keypoint clips (51 words, 401 KB) + CREDITS.md
  notebooks/                   Colab/Kaggle GPU baseline (faster-whisper + IndicTrans2)
  tests/                       32 offline unit tests (python -m pytest -q)
  results/                     benchmark data (*.jsonl), report/tables.md, figures/*.png
  REPORT_GUIDE.md              chapter-by-chapter guide for the project report
slr/                         sign-language library: landmarks, features, models, live segmentation
web/                         sign dashboard (live.py, live.html) and evaluator (app.py)
scripts/                     dataset extraction + training (INCLUDE, Google ISLR, letters)
tools/                       record / evaluate clips, export models, make Kaggle notebooks
models/                      trained sign models (*.pt PyTorch, *_np.npz numpy)
notebooks/  dist/            generated Kaggle notebooks and code bundle
pi/                          Raspberry Pi edition of the sign recogniser (WebSocket server, systemd unit)
demo/app.py                  minimal OpenCV desktop demo
app.py  gunicorn.conf.py     Render deployment of the sign dashboard
requirements.txt             Render (sign dashboard only) · requirements-local.txt: laptop + training
TEAM_TRAINING_GUIDE.md       click-by-click Kaggle training guide
```

## Experiments & report

Run from `samvaad/` (every script is resumable and appends to `results/*.jsonl`):

| # | Command | Measures |
|---|---|---|
| E1 E2 E5 | `python -m bench.run_pipeline --n 8` | stage latency, ASR WER/CER, end-to-end chrF |
| E2b | `python -m bench.eval_noise --asr sarvam --langs all --n 8 --conds clean` | ASR provider comparison |
| E3 | `python -m bench.eval_mt --n 10 --mt sarvam` | BLEU / chrF++ / latency |
| E4 | `python -m bench.eval_tts_roundtrip --n 5 --asr sarvam` | TTS intelligibility |
| E6 | `python -m bench.eval_noise --asr sarvam --langs en,hi --n 5` | WER vs SNR, telephone band |
| E7 | `python -m bench.eval_vad --n 20` (offline) | VAD pause trade-off |
| E8 | `python -m bench.make_colab_bundle` + `notebooks/colab_baselines.ipynb` | open-source GPU baseline (optional) |
| E9 | `python -m bench.eval_concurrency --sessions 1,3,5` | concurrent users |
| report | `python -m bench.make_report` | `results/report/tables.md`, `results/figures/*.png` |

Issues found and fixed during evaluation (documented in [samvaad/REPORT_GUIDE.md](samvaad/REPORT_GUIDE.md)): rate-limited
requests polluting latency (now excluded and flagged), duplicate FLEURS sentences inflating counts (de-duplicated),
aliasing in the telephone-band simulation (caught by a unit test, replaced by an FFT band-pass and re-measured), free
Google Translate endpoint blocked (replaced by keyed API + MyMemory fallback), Groq's 100 requests/day limit (routing).

---

## Sign-language recogniser

Real-time recognition of **American (ASL)** and **Indian (ISL)** sign language. Everything runs locally on CPU: hand and
body landmarks come from [MediaPipe](https://ai.google.dev/edge/mediapipe); the classifiers are small (a ~1.7 MB
transformer for words, a tiny MLP for letters) and need no GPU at inference time. Inside SAMVAAD it is the *Sign → Speech*
tab; it also runs stand-alone:

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-local.txt
python web/live.py --models models          # http://localhost:5001
```

Options: `--models <dir>`, `--port <n>` (default 5001), `--host 0.0.0.0` (serve other devices; the camera then needs HTTPS).
`requirements-local.txt` includes PyTorch, needed only to **train** or **export** models.

### Using the dashboard
0. **Start camera** / **Stop camera** (stopping releases the camera completely).
1. Choose **Words** or **Letters** and **ISL** or **ASL**. The bottom panel lists every sign the model knows.
2. **Words, Auto mode**: sign one word, then lower your hands. It is decoded ~0.7 s after your hands leave. Results above
   *Min. confidence* join the sentence; for uncertain results tap the correct word among the top-3.
3. **Words, Hold to sign**: hold the button (or `Space`) for the duration of the sign.
4. **Upload a video**: *One sign in the video* or *Several signs*. Sampled at ~15 fps; first 40 s / 100 MB.
5. **Letters (ASL)**: hold each letter steady for about a second; `space` and `del` act as keys.
6. **Speak**: pick a language next to *Speak* to hear the sentence translated by SAMVAAD.

Best results: even lighting, plain background, head + both shoulders + both hands in view, natural pace.

### Models and accuracy

| Model | Classes | Training data | Validation top-1 | Test top-1 | Test top-3 |
|---|---|---|---|---|---|
| ASL words | 23 | Google ISLR (`asl-signs`) | 92.2 % (n=990) | 86.3 % (n=629) | 95.4 % |
| ISL words | 51 | INCLUDE-50 (AI4Bharat) | 98.5 % (n=65) | 94.6 % (n=167) | 99.4 % |
| ASL letters | 28 | ASL Alphabet images | - | - | - |

Offline numbers on held-out clips filmed under controlled conditions; **expect lower accuracy on your own webcam**,
especially for ISL (~14 training clips per sign).
ASL words: bird, blue, cat, dad, dog, drink, go, green, happy, hello, home, hungry, like, mom, no, please, red, sad, sick,
sleep, thankyou, water, yes. ISL words: [`models/isl_words.json`](models/isl_words.json) (51 signs).

### How it works
```
 webcam frame / video ─► MediaPipe hands + pose ─► 67-point keypoint frame (x, y)
            words: segmenter cuts the stream into signs ─► resample to 32 frames ─► normalise to shoulders ─► Transformer ─► top-3
            letters: one hand ─► wrist-centred features ─► MLP ─► letter, typed once held steady
```
- **Keypoints** (`slr/landmarks.py`): pose 0-24, left hand (21), right hand (21); missing parts are `NaN`.
- **Segmentation** (`slr/live.py`): `WordSegmenter`, `LetterStabiliser`.
- **Word model** (`slr/word_model.py`, `slr/numpy_word_model.py`): 3-layer transformer trained in PyTorch, run in numpy
  (identical output to ~1e-7, ~175 MB less memory).
- **Letter model** (`slr/inference.py`): MLP exported to numpy.

### Improving the models
Record your own data the way you will use the app: in the dashboard's *Wrong? Save this clip as* row (or SAMVAAD's
*Record* button) save 5–10 clips per word → `own_clips/<lang>/train/<word>__own_<time>.npz` (same format as the INCLUDE
keypoints) → copy into the training data and retrain → `python tools/export_words_np.py models`.

### Training from scratch
Training runs on Kaggle/Colab with keypoint files only: `python tools/make_notebooks.py` writes `dist/slr_code.zip` and
`notebooks/*.ipynb` (step-by-step in [TEAM_TRAINING_GUIDE.md](TEAM_TRAINING_GUIDE.md)).

| Step | Notebook / script | Output |
|---|---|---|
| Letters + ISL keypoints (CPU) | `day1_setup_letters_include.ipynb` → `scripts/letters.py`, `scripts/include_extract.py` | `letters/`, `include50/` |
| ASL words (CPU) | `day2a_asl_words.ipynb` → `scripts/asl_words.py` | `asl_words.pt` |
| ISL words (GPU) | `day2b_isl_words.ipynb` → `scripts/train_words.py` | `isl_words.pt` |

`include_extract.py` downloads only the ~955 INCLUDE-50 videos (never the 56 GB archive), extracts keypoints and deletes
each video; resumable.

### Deployment of the sign dashboard (Render)
| Setting | Value |
|---|---|
| Build | `pip install -r requirements.txt && pip uninstall -y opencv-contrib-python opencv-python && pip install --force-reinstall --no-deps opencv-python-headless` |
| Start | `gunicorn app:app` |

~300–360 MB RAM with the numpy models; one user at a time; Render provides HTTPS; the free tier sleeps when idle.
Variables: `PORT`, `SLR_MODELS`, `SLR_MODEL_DIR`. SAMVAAD itself is meant to run on a laptop (`--public` for sharing).

### Other tools
| Command | Purpose |
|---|---|
| `python web/app.py --models models` | evaluator: per-word accuracy and confusions in `results/web_log.csv` |
| `python demo/app.py --models models` | minimal OpenCV demo |
| `python tools/record_clips.py --lang isl --words hello water --per-word 5` | record test clips |
| `python tools/evaluate_clips.py words --lang isl --clips clips` | batch evaluation (top-1/top-3, confusion CSV) |
| `python tools/export_words_np.py models` | convert `.pt` word models to numpy |
| `python pi/ws_server.py --camera 0` | Raspberry Pi edition (see `pi/`) |

## APIs

**SAMVAAD** (`samvaad/server.py`, port 8000)

| Endpoint | Purpose |
|---|---|
| `WS /ws` | speech translation: binary 16 kHz PCM in; `result`, `audio_chunk`, `audio_end` out |
| `WS /ws/room` | conversation room (`join`, audio, `say`) |
| `POST /api/translate_text` | `{text, src, tgt, gender, rate, source}` → translation, romanization, audio |
| `POST /api/to_signs` | `{text, lang, sign_lang}` → English + sign animation frames |
| `GET /api/signlib?lang=isl` · `GET /api/sign_frames/{label}` | sign library status / one animation |
| `GET /api/languages` · `/api/stats` · `/api/netinfo` · `/api/qr` | config, live statistics, share link, QR code |
| `/sign/…` | the sign recogniser below, mounted |

**Sign recogniser** (`web/live.py`; multipart POST)

| Endpoint | Purpose |
|---|---|
| `GET /api/info` | available words and letters per language |
| `POST /api/frame` | one frame (`image`, `kind`, `lang`, `thr`, optional `cmd`) → landmarks, state, decoded sign |
| `POST /api/video` | decode a recording (`video`, `kind`, `lang`, `mode`, `thr`) |
| `POST /api/save_clip` | save a decoded clip (`id`, `lang`, `word`) |

## Data sources & credits
- **INCLUDE** Indian Sign Language dataset – A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, ACM Multimedia 2020
  (AI4Bharat; Zenodo record 4010759, CC BY 4.0): ISL training data and the ISL animation library.
- **Google – Isolated Sign Language Recognition** (Kaggle `asl-signs`): ASL training data and ASL animations.
- **ASL Alphabet** and ISL fingerspelling image datasets: letter models.
- **Google FLEURS / FLORES-200**: speech and translation benchmarks.
- [MediaPipe](https://ai.google.dev/edge/mediapipe) (Google) · [Silero VAD](https://github.com/snakers4/silero-vad) ·
  [Sarvam AI](https://www.sarvam.ai) · [Groq](https://groq.com) · Microsoft Edge neural voices (`edge-tts`) · MyMemory ·
  [Cloudflare quick tunnels](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/).

## Limitations
- Cloud services: needs Internet; latency depends on the network; free tiers are small (Groq 100 requests/day, Sarvam
  prepaid credit). Fallbacks keep the app working at lower quality.
- Benchmarks use small samples (3–10 per cell); results are indicative.
- Sign language: 51 ISL / 23 ASL words, word-by-word (no ISL grammar); webcam accuracy is lower than the test numbers.
- ASL animation library needs a Kaggle API token to build (`python tools/build_signlib.py asl`).
- `--public` links change on every start; the laptop must stay on. Edge-TTS is an unofficial endpoint.

## Troubleshooting
| Problem | Fix |
|---|---|
| Mic / camera blocked | Use `http://localhost`, or HTTPS (`--public` / `--lan`), and allow access in the browser |
| `port … already in use` | Another server is running; the server now picks the next free port automatically |
| `401 / private server` | Open the full link including `?key=…` |
| Translation stops / "used backup" warnings | Provider quota or credit exhausted – fallbacks are active; top up or wait for the daily reset |
| Indic text garbled in the console | `set PYTHONUTF8=1` |
| Nothing decoded in sign mode | Hands visible and well lit, both shoulders in view; check the landmark overlay |
| First start is slow | MediaPipe models (and, for `--public`, `cloudflared`) are downloaded once |
| `No module named …` | Activate the right virtual environment (`samvaad/.venv` for SAMVAAD, `.venv` for the sign dashboard) |
