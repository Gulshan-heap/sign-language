"""Generates colab_baselines.ipynb (E8: open-source baseline on a Colab/Kaggle GPU).
Run:  python notebooks/make_colab_notebook.py     then upload notebooks/colab_baselines.ipynb + results/colab_bundle.zip
"""
import json
from pathlib import Path

cells = []


def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip().splitlines(True)})


md("""# SAMVAAD – E8: open-source baseline on GPU
Runs **faster-whisper large-v3** (ASR) and **IndicTrans2-1B** (MT) on the *same* FLEURS clips and FLORES sentences
as the cloud experiments, and writes rows in the same schema, so `python -m bench.make_report` merges them.

1. Runtime -> Change runtime type -> **GPU (T4)**.  2. Upload `colab_bundle.zip` (from `results/`) to the session.
3. Run all cells.  4. Download `pipeline_colab.jsonl` and `mt_colab.jsonl` into `samvaad/results/`.""")

code("""!pip -q install faster-whisper sacrebleu jiwer sentencepiece IndicTransToolkit
!pip -q install "transformers==4.44.2"   # IndicTrans2's remote code is sensitive to newer transformers; drop this line if it works without
!unzip -q -o colab_bundle.zip -d bundle && ls bundle""")

code("""import json, time, unicodedata, torch, jiwer
from pathlib import Path
from sacrebleu.metrics import CHRF, BLEU
B = Path('bundle'); manifest = json.load(open(B/'manifest.json')); refs = json.load(open(B/'refs.json'))
mtd = json.load(open(B/'mt_sentences.json')); LANGS = json.load(open(B/'langs.json'))
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'; print('device:', GPU)

def normalize(t):
    t = unicodedata.normalize('NFC', t or '').lower()
    return ' '.join(''.join(c if (unicodedata.category(c)[0] in 'LMN' or c.isspace()) else ' ' for c in t).split())
def wer(r, h): r, h = normalize(r), normalize(h); return round(jiwer.wer(r, h), 4) if r else None
def cer(r, h): r, h = normalize(r).replace(' ', ''), normalize(h).replace(' ', ''); return round(jiwer.cer(r, h), 4) if r else None
def chrf(r, h): return round(CHRF(word_order=2).sentence_score(h or '', [r]).score, 2) if r else None""")

code("""from faster_whisper import WhisperModel
asr = WhisperModel('large-v3', device='cuda', compute_type='float16')
def transcribe(path, lang):
    t = time.perf_counter()
    segs, _ = asr.transcribe(path, language=LANGS[lang]['whisper'], beam_size=5, vad_filter=False)
    text = ' '.join(s.text.strip() for s in segs)          # generator: decoding happens here
    return text, (time.perf_counter() - t) * 1000
transcribe(str(next(Path('bundle/audio').rglob('*.wav'))), 'en')   # warm-up (not timed in results)""")

code("""from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor   # if the import path differs in your version: from IndicTransToolkit.processor import IndicProcessor
ip = IndicProcessor(inference=True); MODELS = {}
def get_mt(direction):
    name = {'en-indic': 'ai4bharat/indictrans2-en-indic-1B', 'indic-en': 'ai4bharat/indictrans2-indic-en-1B',
            'indic-indic': 'ai4bharat/indictrans2-indic-indic-1B'}[direction]
    if name not in MODELS:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        m = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.float16).to('cuda').eval()
        MODELS[name] = (tok, m)
    return MODELS[name]
def translate(text, src, tgt):
    s, t = LANGS[src]['flores'], LANGS[tgt]['flores']
    d = 'en-indic' if src == 'en' else 'indic-en' if tgt == 'en' else 'indic-indic'
    tok, m = get_mt(d)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    batch = ip.preprocess_batch([text], src_lang=s, tgt_lang=t)
    enc = tok(batch, truncation=True, padding='longest', return_tensors='pt', return_attention_mask=True).to('cuda')
    with torch.no_grad():
        out = m.generate(**enc, use_cache=True, min_length=0, max_length=256, num_beams=5, num_return_sequences=1)
    dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    res = ip.postprocess_batch(dec, lang=t)[0]
    torch.cuda.synchronize(); return res, (time.perf_counter() - t0) * 1000
translate('Hello, how are you?', 'en', 'hi')   # warm-up""")

code("""TAG = f'colab-faster-whisper-large-v3+indictrans2-1B ({GPU})'
rows = []
for src, clips in manifest.items():
    targets = [t for t in LANGS if t != 'en'] if src == 'en' else ['en']
    for c in clips:
        hyp, asr_ms = transcribe(f"bundle/audio/{src}/{c['file']}", src)
        for tgt in targets:
            out, mt_ms = translate(hyp, src, tgt) if hyp else ('', None)
            ref = refs[src][c['id']].get(tgt)
            rows.append(dict(key=f"{TAG}|{src}|{c['file']}|{tgt}", tag=TAG, asr='faster-whisper-large-v3', mt='indictrans2-1B',
                tts=None, src=src, tgt=tgt, clip=c['file'], sid=c['id'], audio_s=c['dur'], asr_ms=round(asr_ms, 1),
                mt_ms=None if mt_ms is None else round(mt_ms, 1), tts_ms=None, tts_ttfb_ms=None, retried=0,
                src_ref=c['ref'], src_hyp=hyp, tgt_ref=ref, tgt_hyp=out, wer=wer(c['ref'], hyp), cer=cer(c['ref'], hyp),
                chrf=chrf(ref, out) if ref and out else None, error=None))
    print(src, 'done')
open('pipeline_colab.jsonl', 'w', encoding='utf-8').write('\\n'.join(json.dumps(r, ensure_ascii=False) for r in rows))
print(len(rows), 'rows')""")

code("""# text-only MT on the same FLORES sentences as eval_mt.py  (row schema = results/mt.jsonl)
pairs = [('en', l) for l in LANGS if l != 'en'] + [(l, 'en') for l in LANGS if l != 'en']
mrows = []
for s, t in pairs:
    for sid in mtd['ids']:
        text, ref = mtd['text'][s][sid], mtd['text'][t][sid]
        hyp, ms = translate(text, s, t)
        mrows.append(dict(key=f'indictrans2-1B-gpu|{s}-{t}|{sid}', mt='indictrans2-1B-gpu', src=s, tgt=t, sid=sid,
                          chars=len(text), mt_ms=round(ms, 1), retried=0, hyp=hyp, ref=ref, chrf=chrf(ref, hyp)))
    print(s, t, 'done')
open('mt_colab.jsonl', 'w', encoding='utf-8').write('\\n'.join(json.dumps(r, ensure_ascii=False) for r in mrows))
from google.colab import files   # on Kaggle: download from the output panel instead
files.download('pipeline_colab.jsonl'); files.download('mt_colab.jsonl')""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("colab_baselines.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
