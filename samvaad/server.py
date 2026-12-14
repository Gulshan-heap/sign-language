"""SAMVAAD unified server: speech <-> speech translation + sign language -> speech, one process, one page.

    python server.py            ->  http://localhost:8000   (camera / mic need localhost or HTTPS)

Speech
  WS   /ws                   client -> binary 16 kHz mono int16 PCM, JSON {"cmd":"config"|"reset", ...}
                             server -> {"type":"vad"} | {"type":"result"} | {"type":"audio_chunk"} | {"type":"audio_end"}
  POST /api/translate_text   {text, src, tgt, mt, tts, speak}   typed text, and the sign -> speech bridge
  GET  /api/languages        languages + provider choices
  GET  /api/stats            live-usage statistics from results/live_log.jsonl
Sign language (the existing ISL/ASL recogniser, web/live.py, mounted unchanged)
  /sign/                     camera dashboard;  /sign/api/frame, /sign/api/video, /sign/api/info ...
Report
  /figures/*.png             benchmark figures produced by `python -m bench.make_report`
"""
import argparse
import asyncio
import base64
import importlib.util
import json
import os
import statistics
import time
import uuid
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from config import LANGS, RESULTS
from metrics import log_jsonl
from pipeline import run_text, run_utterance
import public
import rooms
import signlib
from providers import CHOICES, get_mt, get_tts
from streaming import can_stream, stream_tts
from vad import Segmenter

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEB = HERE / "web"
app = FastAPI(title="SAMVAAD")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.add_middleware(public.AccessKeyMiddleware)      # no-op unless an access key is set (--public)
SIGN = {"ok": False, "error": None}


def _log(row: dict, source: str):
    slim = {k: v for k, v in row.items() if k not in ("audio_b64", "outputs")}
    log_jsonl({"ts": time.time(), "source": source, **slim})


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/languages")
async def languages():
    return {"languages": {k: {"name": v["name"], "tts": "edge" if v["edge"] else "sarvam", "rtl": k == "ur",
                              "core": k in config.CORE} for k, v in LANGS.items()},
            "providers": CHOICES, "sign": SIGN,
            "defaults": {"asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT, "tts": config.DEFAULT_TTS}}


@app.get("/api/stats")
async def stats():
    """Aggregate of every live request so far (the demo doubles as a measurement)."""
    p = RESULTS / "live_log.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []
    ok = [r for r in rows if not r.get("error")]

    def med(key):
        v = [r["timings"][key] for r in ok if isinstance(r.get("timings", {}).get(key), (int, float))]
        return round(statistics.median(v)) if v else None
    by_pair = {}
    for r in ok:
        if isinstance(r.get("tgt"), str):
            by_pair.setdefault(f"{r['src']}→{r['tgt']}", []).append(r["timings"].get("e2e_ms") or r["timings"].get("total_ms"))
    figures = sorted(f.name for f in (RESULTS / "figures").glob("*.png")) if (RESULTS / "figures").exists() else []
    return {"requests": len(rows), "errors": len(rows) - len(ok),
            "fallbacks": sum(len(r.get("fallbacks") or []) for r in rows),
            "by_source": {s: sum(r.get("source") == s for r in rows) for s in ("voice", "text", "sign", "room")},
            "median_ms": {k: med(k) for k in ("asr_ms", "mt_ms", "tts_ms", "tts_ttfb_ms", "first_audio_ms", "e2e_ms")},
            "pairs": {k: {"n": len(v), "median_ms": round(statistics.median([x for x in v if x] or [0]))}
                      for k, v in sorted(by_pair.items(), key=lambda kv: -len(kv[1]))[:12]},
            "figures": figures}


class TextReq(BaseModel):
    text: str
    src: str = "en"
    tgt: str = "hi"
    mt: str | None = None
    tts: str | None = None
    speak: bool = True
    source: str = "text"          # "text" (typed) or "sign" (from the sign-language recogniser)
    gender: str = "female"
    rate: int = 0


@app.post("/api/translate_text")
async def translate_text(req: TextReq):
    if req.src not in LANGS or req.tgt not in LANGS:
        return {"error": f"language must be one of {list(LANGS)}"}
    r = await run_text(req.text, req.src, req.tgt, req.mt, req.tts, req.speak,
                       {"gender": req.gender, "rate": req.rate})
    _log(r, "sign" if req.source == "sign" else "text")
    return r


# ---------- speech / text -> sign language animation ----------
@app.get("/api/signlib")
async def sign_library(lang: str = "isl"):
    """Which words of the ISL/ASL vocabulary have an animation, and where it comes from (recorded / dataset)."""
    return signlib.status(lang if lang in signlib.SIGN_LANGS else "isl")


class SignReq(BaseModel):
    text: str
    lang: str = "en"              # language of the text
    sign_lang: str = "isl"        # isl | asl


@app.post("/api/to_signs")
async def to_signs(req: SignReq):
    """Any language -> English (sign labels are English words) -> sequence of sign animations."""
    english, err = req.text, None
    if req.lang != "en" and req.lang in LANGS:
        try:
            english = await get_mt(config.DEFAULT_MT).translate(req.text, req.lang, "en")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
    sl = req.sign_lang if req.sign_lang in signlib.SIGN_LANGS else "isl"
    seq = signlib.to_signs(english, sl) if not err else []
    return {"english": english, "signs": seq, "error": err,
            "matched": sum(1 for s in seq if s["label"]), "animated": sum(1 for s in seq if s["frames"])}


@app.get("/api/sign_frames/{label}")
async def sign_frames(label: str, lang: str = "isl"):
    return {"label": label, "frames": signlib.frames(label, lang if lang in signlib.SIGN_LANGS else "isl")}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    cfg = {"src": "auto", "tgt": "hi", "asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT,
           "tts": config.DEFAULT_TTS, "speak": True, "min_silence_ms": 800, "stream": True,
           "gender": "female", "rate": 0}
    seg = Segmenter(min_silence_ms=cfg["min_silence_ms"])
    queue: asyncio.Queue = asyncio.Queue()

    async def send(obj):
        await sock.send_text(json.dumps(obj, ensure_ascii=False))

    async def worker():
        """Utterances are processed strictly in order so translated speech never overlaps."""
        while True:
            pcm, t_end, snap = await queue.get()
            queued_ms = (time.perf_counter() - t_end) * 1000
            tgt = snap["tgt"]
            streaming = (snap["stream"] and snap["speak"] and isinstance(tgt, str) and can_stream(tgt, snap["tts"]))
            voice = {"gender": snap["gender"], "rate": snap["rate"]}
            res = await run_utterance(pcm, None if snap["src"] == "auto" else snap["src"], tgt, snap["asr"],
                                      snap["mt"], snap["tts"], snap["speak"] and not streaming, voice)
            tm = res["timings"]
            tm["endpoint_ms"] = snap["min_silence_ms"]        # silence the VAD waits for before it may cut
            tm["queue_ms"] = round(queued_ms, 1)               # waiting behind earlier utterances
            pre = tm["endpoint_ms"] + tm["queue_ms"] + tm.get("asr_ms", 0) + tm.get("mt_ms", 0)
            rid = uuid.uuid4().hex[:8]
            res.update(type="result", id=rid, streaming=bool(streaming and not res.get("error") and res.get("tgt_text")))
            if not res["streaming"]:
                tm["first_audio_ms"] = round(pre + tm.get("tts_ms", 0), 1)    # whole clip must arrive first
                tm["e2e_ms"] = round(tm["endpoint_ms"] + tm["queue_ms"] + tm["total_ms"], 1)
                _log(res, "voice")
                try:
                    await send(res)
                except Exception:
                    return
                continue
            # streaming: show the text now, then forward speech chunk by chunk
            try:
                await send(res)
                s = await stream_tts(sock, rid, res["tgt_text"], tgt, voice["gender"], voice["rate"])
                if s.get("error") and not s.get("chunks"):         # Edge failed before any audio -> full-clip fallback
                    res.setdefault("fallbacks", []).append({"stage": "tts", "failed": "edge-stream", "error": s["error"]})
                    full = await get_tts("auto").synth(res["tgt_text"], tgt, **voice)
                    await send({"type": "audio_full", "id": rid, "audio_mime": full["mime"],
                                "audio_b64": base64.b64encode(full["audio"]).decode()})
                    s = {"ttfb_ms": full["ttfb_ms"], "tts_ms": full["ttfb_ms"]}
                tm["tts_ms"], tm["tts_ttfb_ms"] = s.get("tts_ms"), s.get("ttfb_ms")
                tm["first_audio_ms"] = round(pre + (s.get("ttfb_ms") or 0), 1)
                tm["e2e_ms"] = round(pre + (s.get("tts_ms") or 0), 1)
                await send({"type": "audio_end", "id": rid, "timings": tm, "fallbacks": res.get("fallbacks", []),
                            "error": s.get("error")})
            except Exception:
                return
            finally:
                _log(res, "voice")

    task = asyncio.create_task(worker())
    try:
        while True:
            m = await sock.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                pcm = np.frombuffer(m["bytes"], dtype=np.int16)
                for utt, t_end in seg.feed(pcm):
                    await send({"type": "vad", "state": "utterance", "s": round(len(utt) / 16000, 2)})
                    queue.put_nowait((utt, t_end, dict(cfg)))
            elif m.get("text"):
                msg = json.loads(m["text"])
                if msg.get("cmd") == "config":
                    cfg.update({k: v for k, v in msg.items() if k in cfg})
                    seg.sil_chunks = max(1, int(cfg["min_silence_ms"] / 32))
                elif msg.get("cmd") == "reset":       # client calls this when it resumes the mic after playback
                    seg.reset()
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


# ---------- sign language: mount the existing Flask recogniser (web/live.py) unchanged under /sign ----------
def mount_sign():
    try:
        from a2wsgi import WSGIMiddleware
        os.environ.setdefault("SLR_MODELS", str(REPO / "models"))
        spec = importlib.util.spec_from_file_location("sign_live", REPO / "web" / "live.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                  # module import runs init(): loads MediaPipe + word models

        @app.get("/sign")
        async def sign_slash():
            return RedirectResponse("/sign/")
        app.mount("/sign", WSGIMiddleware(mod.app))
        SIGN["ok"] = True
    except Exception as e:                            # speech translation keeps working without it
        SIGN["error"] = f"{type(e).__name__}: {e}"
        print("sign-language module disabled:", SIGN["error"])


# ---------- conversation rooms + phone access ----------
@app.websocket("/ws/room")
async def room_ws(sock: WebSocket):
    await rooms.handle(sock)


NET = {"url": None, "lan": False, "public": False, "share": None}


def lan_ip() -> str:
    """The laptop's Wi-Fi/LAN address (UDP 'connect' only picks a route; no packet is sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


@app.get("/api/netinfo")
async def netinfo():
    """share = the link others can open (public tunnel + key, or the LAN address); None = this laptop only."""
    return {"url": NET["url"], "lan": NET["lan"], "public": NET["public"], "share": NET["share"],
            "rooms": {c: len(m) for c, m in rooms.ROOMS.items()}}


@app.get("/api/qr")
async def qr(text: str):
    """QR code (SVG) so a phone can open the room link by scanning."""
    import io

    import qrcode
    import qrcode.image.svg
    from fastapi.responses import Response
    buf = io.BytesIO()
    qrcode.make(text[:500], image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2).save(buf)
    return Response(buf.getvalue(), media_type="image/svg+xml")


def self_signed_cert(ip: str):
    """Create (once) a self-signed certificate for this laptop's LAN IP: phones only allow the microphone and
    camera on HTTPS. Browsers show a warning for self-signed certificates -> 'Advanced' -> 'Proceed'."""
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    d = HERE / "certs"
    d.mkdir(exist_ok=True)
    crt, key = d / f"samvaad-{ip}.pem", d / f"samvaad-{ip}-key.pem"
    if crt.exists() and key.exists():
        return str(crt), str(key)
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SAMVAAD local server")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address(ip)),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .sign(k, hashes.SHA256()))
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    return str(crt), str(key)


mount_sign()
(RESULTS / "figures").mkdir(exist_ok=True)
app.mount("/figures", StaticFiles(directory=RESULTS / "figures"), name="figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help="default 8000, or 8443 with --lan")
    ap.add_argument("--lan", action="store_true",
                    help="serve HTTPS on the local network so phones can join (self-signed certificate)")
    ap.add_argument("--public", action="store_true",
                    help="share over the Internet through a free Cloudflare tunnel, protected by an access key")
    a = ap.parse_args()
    sign_state = "on" if SIGN["ok"] else "off"

    def free_port(want: int) -> int:
        """First free port from `want` upward (e.g. when another SAMVAAD window already uses 8000)."""
        import socket
        for p in range(want, want + 20):
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", p))
                    if p != want:
                        print(f"port {want} is busy (another server running?) -> using port {p}")
                    return p
                except OSError:
                    continue
        raise SystemExit(f"no free port between {want} and {want + 19}")

    if a.public:
        port, key = free_port(a.port or 8000), public.new_key()
        NET.update(url=f"http://localhost:{port}", share=None, public=True)

        def got_url(u):
            NET.update(url=u, share=f"{u}/?key={key}")
            print(f"\n  SAMVAAD is online:  {NET['share']}\n  Send this link to the others (keep it private: it "
                  f"uses your API credits). This laptop: http://localhost:{port}/?key={key}\n", flush=True)
        tunnel = public.start_tunnel(port, got_url)
        print("starting Cloudflare tunnel ...", flush=True)
        try:
            uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
        finally:
            tunnel.terminate()
    elif a.lan:
        ip, port = lan_ip(), free_port(a.port or 8443)
        crt, key = self_signed_cert(ip)
        NET.update(url=f"https://{ip}:{port}", lan=True, share=f"https://{ip}:{port}")
        print(f"SAMVAAD on {NET['url']}  (phones on the same Wi-Fi; accept the certificate warning once)"
              f"  | this laptop: https://localhost:{port}  | sign language: {sign_state}")
        uvicorn.run(app, host="0.0.0.0", port=port, ssl_certfile=crt, ssl_keyfile=key, log_level="warning")
    else:
        port = free_port(a.port or 8000)
        NET.update(url=f"http://localhost:{port}", lan=False)
        print(f"SAMVAAD on {NET['url']}  (sign language: {sign_state}; use --lan for phones)")
        uvicorn.run(app, host=a.host, port=port, log_level="warning")
