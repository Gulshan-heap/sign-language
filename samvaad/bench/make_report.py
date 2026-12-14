"""Turn results/*.jsonl into report-ready markdown tables (results/report/tables.md) and PNG figures
(results/figures/). Experiments with no data yet are skipped, so it can be run at any time.

    python -m bench.make_report
"""
import glob
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.common import LANGS, RESULTS, corpus_scores  # noqa: E402

FIG = RESULTS / "figures"
REP = RESULTS / "report"
FIG.mkdir(exist_ok=True)
REP.mkdir(exist_ok=True)
OUT = []


def load(pattern: str):
    rows = []
    for p in sorted(glob.glob(str(RESULTS / pattern))):
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return pd.DataFrame(rows) if rows else None


def p(x, q):
    return x.quantile(q)


def section(title, df, note=""):
    OUT.append(f"\n### {title}\n")
    if note:
        OUT.append(note + "\n")
    OUT.append(df.to_markdown(floatfmt=".1f") + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160)
    plt.close()


def pair(df):
    return df["src"] + "→" + df["tgt"]


def e1_e2_e5():
    df = load("pipeline*.jsonl")
    if df is None:
        return
    df = df[df["error"].isna()].copy()
    for c in ("tts_ms", "mt_ms", "asr_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["e2e_ms"] = df["asr_ms"] + df["mt_ms"].fillna(0) + df["tts_ms"].fillna(0)
    df["pair"] = pair(df)
    # Rows where a provider answered 429/5xx and the client slept in backoff measure the rate limit, not the
    # service latency -> excluded from latency statistics (accuracy metrics still use every row).
    lat = df[df["retried"].fillna(0) == 0]
    g = lat.groupby(["tag", "pair"])
    t = pd.DataFrame({"n": g.size(), "ASR p50": g["asr_ms"].median(), "MT p50": g["mt_ms"].median(),
                      "TTS p50": g["tts_ms"].median(), "E2E p50": g["e2e_ms"].median(),
                      "E2E p95": g["e2e_ms"].apply(lambda x: p(x, .95))})
    tot = df.groupby(["tag", "pair"]).size()
    t = t.reindex(tot.index)
    t["excluded (retried)"] = (tot - t["n"].fillna(0)).astype(int)
    t["n"] = t["n"].fillna(0).astype(int)
    section("E1 – Latency per stage (ms) – excludes the VAD end-of-speech wait", t,
            "ASR time is the time for one cloud call on the whole utterance (not streaming). Requests that hit a "
            "rate limit and were retried are excluded (last column); NaN = every request in that group was retried.")
    first = t.index.get_level_values(0)[0]
    s = t.loc[first][["ASR p50", "MT p50", "TTS p50"]].fillna(0)
    s.plot(kind="bar", stacked=True, figsize=(9, 4.5), color=["#5b8def", "#f5922b", "#2bb38a"])
    plt.ylabel("median latency (ms)")
    plt.title(f"E1: where the time goes ({first})")
    plt.xticks(rotation=45, ha="right")
    savefig("e1_latency_stacked.png")

    u = df.drop_duplicates(["tag", "src", "clip"])
    g2 = u.groupby(["tag", "src"])
    e2 = pd.DataFrame({"clips": g2.size(), "WER %": 100 * g2["wer"].mean(), "CER %": 100 * g2["cer"].mean()})
    section("E2 – ASR accuracy on FLEURS (lower is better)", e2)
    e2["WER %"].unstack(0).plot(kind="bar", figsize=(8, 4))
    plt.ylabel("WER %")
    plt.title("E2: ASR word error rate by language")
    savefig("e2_asr_wer.png")

    c = df.dropna(subset=["chrf"]).groupby(["tag", "pair"])["chrf"].agg(["count", "mean"]).rename(
        columns={"count": "n", "mean": "chrF"})
    if len(c):
        section("E5 – End-to-end quality: speech → translated text vs human reference (chrF, higher is better)", c)
        c["chrF"].unstack(0).plot(kind="bar", figsize=(9, 4))
        plt.ylabel("chrF")
        plt.title("E5: end-to-end translation quality")
        plt.xticks(rotation=45, ha="right")
        savefig("e5_end_to_end_chrf.png")


def e3():
    df = load("mt*.jsonl")
    if df is None:
        return
    rows = []
    for (mt, s, t), g in df.groupby(["mt", "src", "tgt"]):
        sc = corpus_scores(g["ref"].tolist(), g["hyp"].tolist())
        rows.append({"mt": mt, "pair": f"{s}→{t}", "n": len(g), "BLEU": sc["bleu"], "chrF++": sc["chrf2"],
                     "p50 ms": g["mt_ms"].median(), "p95 ms": g["mt_ms"].quantile(.95)})
    t = pd.DataFrame(rows).set_index(["mt", "pair"])
    section("E3 – Machine translation quality & latency (FLORES sentences)", t,
            "BLEU = spBLEU (FLORES-200 tokenizer); chrF++ is the more reliable metric for Indic languages.")
    t["chrF++"].unstack(0).plot(kind="bar", figsize=(9, 4))
    plt.ylabel("chrF++")
    plt.title("E3: translation quality by direction")
    plt.xticks(rotation=45, ha="right")
    savefig("e3_mt_chrf.png")


def e4():
    df = load("tts.jsonl")
    if df is None:
        return
    g = df.groupby(["tts", "lang"])
    t = pd.DataFrame({"n": g.size(), "round-trip WER %": 100 * g["wer"].mean(), "CER %": 100 * g["cer"].mean(),
                      "TTS p50 ms": g["tts_ms"].median(), "first-byte p50 ms": g["tts_ttfb_ms"].median(),
                      "audio s/char": g.apply(lambda x: (x["audio_s"].sum() / x["chars"].sum()))})
    section("E4 – TTS intelligibility (TTS → ASR round trip) and latency", t)
    t["round-trip WER %"].unstack(0).plot(kind="bar", figsize=(7, 4))
    plt.ylabel("WER %")
    plt.title("E4: intelligibility of synthesized speech")
    savefig("e4_tts_roundtrip.png")


def e6():
    df = load("noise.jsonl")
    if df is None:
        return
    # E2b: ASR provider comparison on the SAME clean clips. Sarvam from the clean-audio run; Groq from the complete
    # pipeline run (its own clean re-run was cut short by the 100-requests/day free-tier limit).
    cl = df[(df["cond"] == "clean") & (df["asr"] != "groq")][["lang", "asr", "clip", "wer", "cer", "asr_ms", "retried"]]
    pl = load("pipeline.jsonl")
    if pl is not None:
        gq = pl[pl["asr"] == "groq"].drop_duplicates(["src", "clip"]).rename(columns={"src": "lang"})
        cl = pd.concat([cl, gq[["lang", "asr", "clip", "wer", "cer", "asr_ms", "retried"]]])
    if cl["asr"].nunique() > 1:
        ok = cl[cl["retried"].fillna(0) == 0]
        g = cl.groupby(["lang", "asr"])
        cmp_ = pd.DataFrame({"clips": g.size(), "WER %": 100 * g["wer"].mean(), "CER %": 100 * g["cer"].mean(),
                             "ASR p50 ms (no retries)": ok.groupby(["lang", "asr"])["asr_ms"].median()})
        section("E2b – ASR provider comparison on the same clean FLEURS clips", cmp_,
                "This comparison decides the ASR routing (config.ASR_ROUTE).")
        cmp_["WER %"].unstack("asr").plot(kind="bar", figsize=(8, 4))
        plt.ylabel("WER %")
        plt.title("E2b: ASR provider comparison (lower is better)")
        savefig("e2b_asr_provider_comparison.png")
    order = ["clean", "snr20", "snr10", "snr5", "snr0", "phone"]
    t = df.groupby(["asr", "lang", "cond"])["wer"].mean().mul(100).unstack("cond")
    t = t[[c for c in order if c in t.columns]]
    t = t[t.notna().sum(axis=1) > 1]                      # only (provider, language) pairs that were tested under noise
    section("E6 – ASR word error rate (%) under white noise (SNR in dB) and a 300-3400 Hz telephone band", t)
    plt.figure(figsize=(7, 4))
    for (asr, lang), row in t.iterrows():
        r = row[[c for c in ["clean", "snr20", "snr10", "snr5", "snr0"] if c in row.index]]
        plt.plot(r.index, r.values, marker="o", label=f"{lang} ({asr})")
    plt.ylabel("WER %")
    plt.xlabel("condition (SNR in dB)")
    plt.title("E6: robustness to additive white noise")
    plt.legend()
    plt.grid(alpha=.3)
    savefig("e6_noise_wer.png")


def e7():
    df = load("vad.jsonl")
    if df is None:
        return
    t = df.pivot(index="min_silence_ms", columns="lang", values="split_rate").mul(100)
    section("E7 – % of single sentences wrongly cut into several utterances, by VAD end-of-speech silence", t,
            "Each setting also adds that many ms of waiting before the pipeline can start.")
    t.plot(marker="o", figsize=(7, 4))
    plt.ylabel("sentences split %")
    plt.xlabel("end-of-speech silence (ms) = added latency")
    plt.title("E7: VAD trade-off")
    plt.grid(alpha=.3)
    savefig("e7_vad_tradeoff.png")


def e9():
    df = load("concurrency.jsonl")
    if df is None:
        return
    g = df.groupby("sessions")
    t = pd.DataFrame({"requests": g.size(), "success %": 100 * g["ok"].mean(),
                      "p50 ms": g.apply(lambda x: x[x["ok"]]["wall_ms"].median()),
                      "p95 ms": g.apply(lambda x: x[x["ok"]]["wall_ms"].quantile(.95)),
                      "retries": g["retried"].sum()})
    section("E9 – Concurrent sessions", t)
    t[["p50 ms", "p95 ms"]].plot(marker="o", figsize=(6, 4))
    plt.ylabel("end-to-end ms (excl. VAD wait)")
    plt.title("E9: latency vs concurrent sessions")
    plt.grid(alpha=.3)
    savefig("e9_concurrency.png")


if __name__ == "__main__":
    for f in (e1_e2_e5, e3, e4, e6, e7, e9):
        try:
            f()
        except Exception as e:  # keep going: a missing experiment must not block the others
            print(f"{f.__name__}: skipped ({type(e).__name__}: {e})")
    (REP / "tables.md").write_text("\n".join(OUT), encoding="utf-8")
    print(f"wrote {REP / 'tables.md'} and figures in {FIG}")
