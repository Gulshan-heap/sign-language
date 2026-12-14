"""Conversation rooms: several people, each on their own phone/laptop, each in their own language.

Join:   WS /ws/room  first message {"cmd":"join", "room":"ABCD", "name":"Asha", "lang":"ta", "gender":"female"}
Speak:  binary 16 kHz PCM (VAD cuts utterances) or {"cmd":"say", "text": "..."} for typed messages.
When someone speaks, ASR runs ONCE, then MT+TTS run once per distinct listener language (concurrently), and every
member receives {"type":"room_msg"} with the text (+ romanization, + audio) in THEIR language. Members who share the
speaker's language get the original text only (they heard the speaker directly).
"""
import asyncio
import json
import time
import uuid

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from config import LANGS
from metrics import log_jsonl
from pipeline import run_text, run_utterance
from translit import romanize
from vad import Segmenter

ROOMS: dict[str, dict] = {}       # code -> {member_id: Member}


class Member:
    def __init__(self, sock, name, lang, gender):
        self.id, self.sock, self.name, self.lang, self.gender = uuid.uuid4().hex[:6], sock, name, lang, gender
        self.lock = asyncio.Lock()   # one sender at a time per socket

    async def send(self, obj):
        async with self.lock:
            await self.sock.send_text(json.dumps(obj, ensure_ascii=False))


async def broadcast_state(code):
    members = ROOMS.get(code, {})
    state = {"type": "room_state", "room": code,
             "members": [{"id": m.id, "name": m.name, "lang": m.lang, "lang_name": LANGS[m.lang]["name"]}
                         for m in members.values()]}
    await asyncio.gather(*[m.send(state) for m in members.values()], return_exceptions=True)


async def deliver(code, speaker: Member, src_text, outputs: dict, timings, error=None, typed=False):
    """outputs: lang -> {"tgt_text","tgt_roman","audio_b64","audio_mime"}"""
    mid = uuid.uuid4().hex[:8]
    base = {"type": "room_msg", "id": mid, "from": speaker.name, "from_id": speaker.id, "src_lang": speaker.lang,
            "src_text": src_text, "src_roman": romanize(src_text, speaker.lang), "timings": timings,
            "error": error, "typed": typed, "ts": time.time()}
    sends = []
    for m in list(ROOMS.get(code, {}).values()):
        msg = dict(base, self=m.id == speaker.id, lang=m.lang)
        if m.id != speaker.id and m.lang != speaker.lang and m.lang in outputs:
            o = outputs[m.lang]
            msg.update(text=o.get("tgt_text"), roman=o.get("tgt_roman"), audio_b64=o.get("audio_b64"),
                       audio_mime=o.get("audio_mime"), out_error=o.get("error"))
        else:
            msg.update(text=src_text, roman=base["src_roman"])
        sends.append(m.send(msg))
    await asyncio.gather(*sends, return_exceptions=True)
    log_jsonl({"ts": time.time(), "source": "room", "room": code, "src": speaker.lang,
               "tgt": sorted(outputs), "src_text": src_text, "timings": timings, "error": error})


def listener_langs(code, speaker):
    return sorted({m.lang for m in ROOMS.get(code, {}).values() if m.id != speaker.id and m.lang != speaker.lang})


async def handle(sock: WebSocket):
    await sock.accept()
    try:
        hello = json.loads(await sock.receive_text())
    except Exception:
        await sock.close()
        return
    code = str(hello.get("room", "")).upper()[:8] or "MAIN"
    lang = hello.get("lang") if hello.get("lang") in LANGS else "en"
    me = Member(sock, str(hello.get("name") or "Guest")[:24], lang, hello.get("gender", "female"))
    ROOMS.setdefault(code, {})[me.id] = me
    await me.send({"type": "joined", "room": code, "id": me.id})
    await broadcast_state(code)
    seg, queue = Segmenter(min_silence_ms=800), asyncio.Queue()

    async def worker():
        while True:
            kind, payload = await queue.get()
            targets = listener_langs(code, me)
            voice = {"gender": me.gender, "rate": 0}
            if kind == "audio":
                if targets:
                    res = await run_utterance(payload, me.lang, targets, speak=True, voice=voice)
                    outs = {o["tgt"]: o for o in res.get("outputs", [])}
                else:                                  # everyone speaks my language: transcript only
                    res = await run_utterance(payload, me.lang, me.lang, speak=False)
                    outs = {}
                await deliver(code, me, res.get("src_text", ""), outs, res.get("timings"), res.get("error"))
            else:
                rs = await asyncio.gather(*[run_text(payload, me.lang, t, speak=True, voice=voice) for t in targets])
                await deliver(code, me, payload, {r["tgt"]: r for r in rs},
                              {"mt_ms": max([r["timings"].get("mt_ms", 0) for r in rs] or [0])}, typed=True)

    task = asyncio.create_task(worker())
    try:
        while True:
            m = await sock.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                for utt, _ in seg.feed(np.frombuffer(m["bytes"], dtype=np.int16)):
                    await me.send({"type": "vad", "state": "utterance"})
                    queue.put_nowait(("audio", utt))
            elif m.get("text"):
                msg = json.loads(m["text"])
                if msg.get("cmd") == "say" and str(msg.get("text", "")).strip():
                    queue.put_nowait(("text", str(msg["text"]).strip()[:500]))
                elif msg.get("cmd") == "reset":
                    seg.reset()
                elif msg.get("cmd") == "update":       # change my language / voice without rejoining
                    if msg.get("lang") in LANGS:
                        me.lang = msg["lang"]
                    me.gender = msg.get("gender", me.gender)
                    await broadcast_state(code)
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
        ROOMS.get(code, {}).pop(me.id, None)
        if not ROOMS.get(code):
            ROOMS.pop(code, None)
        else:
            await broadcast_state(code)
