# SAMVAAD – what goes into the minor-project report

Every number below comes from `results/report/tables.md`; every figure is in `results/figures/`. Regenerate both with
`python -m bench.make_report` after any new run. Samples are small (5–10 items per cell, limited by free-tier quotas),
so present them as *indicative* and say so.

## 1. Introduction
Language barriers in India (22 scheduled languages) and for the deaf community. Objective: real-time translation
between Indian languages, English and sign language, built from modular, swappable components.

## 2. Literature / technology review
ASR (Whisper, Sarvam Saaras), NMT (IndicTrans2, Sarvam-Translate), neural TTS (Edge voices, Bulbul), VAD (Silero),
sign recognition (MediaPipe landmarks + transformer). Cloud vs on-device trade-offs.

## 3. System architecture  (Results tab of the app has the diagram)
* Speech path: browser mic (16 kHz PCM over WebSocket) → Silero VAD → ASR → MT → streamed TTS.
* Sign path: camera → MediaPipe hand+pose → sign segmenter → word transformer → sentence → same MT + TTS.
* One FastAPI server; the existing Flask sign recogniser mounted unchanged at `/sign/`.
* Reliability: per-language routing, fallback chain (ASR Sarvam→Groq; MT Sarvam→Mayura→Google→MyMemory;
  TTS Edge↔Bulbul), retry with backoff, ordered queue, echo suppression (mic muted while speaking).

## 3b. Features (screenshots of each tab)
Speech ⇄ speech (11 languages, conversation mode, broadcast) · sign → speech · speech → sign (skeleton animation from
recorded keypoints, phrase/synonym/plural matching) · multi-device conversation rooms over HTTPS with QR join ·
romanized subtitles (own transliterator: shared Brahmic Unicode layout + schwa deletion + Dravidian voicing rules) ·
voice gender and speaking rate · CSV and PDF transcripts (browser print engine, correct Indic shaping) · live statistics.

## 4. Implementation
Provider abstraction (`providers/`), single pipeline used by demo **and** benchmarks (`pipeline.py`) so measured
latency = demo latency, streaming TTS (`streaming.py`), VAD state machine (`vad.py`), 13 offline unit tests.

## 5. Experimental setup
Data: Google FLEURS audio + parallel FLORES sentences (same sentence in every language → cross-lingual references).
Metrics: WER/CER (ASR), BLEU (spBLEU) and chrF++ (MT), round-trip WER (TTS), p50/p95 latency, success rate.
Text normalisation keeps Indic vowel signs (a naive regex would delete them and corrupt WER).

## 6. Results  (one subsection per experiment, table + figure each)
| Exp | Finding (current data) | Figure |
|---|---|---|
| E2b ASR providers | Sarvam WER 4.5–17 % on all 6 Indian languages vs Groq Whisper 28–92 %; English similar (5.2 vs 4.5 %) but Sarvam ~6× faster (≈360 ms vs 2.3 s) → routing decision | `e2b_asr_provider_comparison.png` |
| E3 MT quality | chrF++ en→X: hi 67.5, te 60.8, pa 58.6, ta 54.5, mr 52.0, bn 44.6; X→en 48.6–59.8; ≈0.7–0.9 s per sentence | `e3_mt_chrf.png` |
| E4 TTS | round-trip WER 6–13 % → synthesized speech is intelligible; full-clip TTS 2–4.8 s | `e4_tts_roundtrip.png` |
| E1/E5 pipeline | end-to-end chrF and per-stage latency; TTS is the largest stage → motivated streaming | `e1_latency_stacked.png`, `e5_end_to_end_chrf.png` |
| Streaming TTS | first audio chunk ≈0.9 s after the text vs ≈1.2 s+ for the full clip (live log keeps collecting: Results tab) | live stats |
| E6 noise | Sarvam WER stays ≤ 7.4 % down to 5 dB SNR; at 0 dB English 32.7 %, Hindi 10.5 %; 300–3400 Hz phone band ≈ 4 % | `e6_noise_wer.png` |
| E7 VAD | silence 600 ms cuts 10–30 % of sentences, 800 ms 0–20 %, 1000 ms 0–10 % → default 800 ms (+200 ms latency) | `e7_vad_tradeoff.png` |
| E9 concurrency | 1→3→5 users: p50 3.5 → 3.9 → 5.8 s, p95 up to 10.2 s, 100 % success | `e9_concurrency.png` |
| Extended langs | Gujarati, Kannada, Malayalam, Urdu working end-to-end (small sample) | tables.md |
| E8 (optional) | faster-whisper + IndicTrans2 on Colab GPU vs cloud – run `notebooks/colab_baselines.ipynb` | – |
| Sign | ISL 51 words: 94.6 % test top-1, ASL 23 words: 86.3 % (from the sign-language part, root README) | – |

## 7. Engineering issues found and fixed  (keep this – it shows method)
1. Rate-limited requests inflated latency → flagged via retry counter, excluded from latency stats.
2. FLEURS repeats each sentence per speaker → evaluation counted duplicates → de-duplicated.
3. Telephone simulation aliased (resampling without an anti-alias filter: a 6 kHz tone folded to 2 kHz) → caught by a
   unit test, replaced with an FFT band-pass (300–3400 Hz), invalid rows quarantined and re-measured.
4. Free Google Translate endpoint blocked on the campus/home network → keyed API + MyMemory fallback.
5. Groq free tier = 100 requests/day → routing + fallback; benchmarks sized to quota.

## 8. Conclusion & future scope
Offline mode (IndicTrans2 + faster-whisper on device), streaming ASR (partial captions), more sign vocabulary and
ISL grammar, speaker diarization, mobile app, fine-tuning on Indian accented speech.

## Demo checklist
`python server.py` → Speech tab (en→hi, hi→en, broadcast) → Sign tab (sign a few words, Speak in Tamil) →
Results tab (live stats + figures). Keep ~₹15 Sarvam credit for the demo; if it runs out, the fallback chain keeps
the demo working (Groq ASR, MyMemory MT, Edge TTS) at lower quality.
